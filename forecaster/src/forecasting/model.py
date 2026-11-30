"""
Transformer that predicts K (=3) possible evader trajectories, each with a probability.

Everything is first moved into the evader's own frame (origin at the evader,
x along its horizontal heading, z up), so the model doesn't care where the
fight happens or which way the evader is pointing.

The encoder reads one token per history step plus a goal token. K learned
queries then decode one trajectory each, as a correction to straight-line
(constant-velocity) motion. Training is winner-takes-all: only the mode
closest to what really happened gets the regression loss, and the
probabilities learn to point at that mode. That's what keeps the other modes
free to cover different manoeuvres.
"""

import torch
from torch import nn


POSITION_SCALE: float = 100.0    # m, own and future positions
VELOCITY_SCALE: float = 100.0    # m/s
RELATIVE_SCALE: float = 1000.0   # m, pursuer offset and range
GOAL_SCALE: float = 5000.0       # m, destination offset
MIN_SCALE: float = 1e-3          # floor on the Laplace scale so the NLL can't blow up

STEP_FEATURES: int = 13
GOAL_FEATURES: int = 4


def frame_of(history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evader's current position plus cos/sin of its heading."""
    origin: torch.Tensor = history[:, -1, 0:3]
    vx, vy = history[:, -1, 3], history[:, -1, 4]
    speed: torch.Tensor = torch.sqrt(vx ** 2 + vy ** 2)
    level: torch.Tensor = speed > 1e-6
    cos = torch.where(level, vx / speed.clamp_min(1e-6), torch.ones_like(vx))
    sin = torch.where(level, vy / speed.clamp_min(1e-6), torch.zeros_like(vy))
    return origin, cos, sin


def rotate(vectors: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Rotate about z into the evader frame (or back out with inverse=True)."""
    shape = (-1,) + (1,) * (vectors.dim() - 2)
    c, s = cos.view(shape), sin.view(shape)
    s = -s if inverse else s
    x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
    return torch.stack([c * x + s * y, -s * x + c * y, z], dim=-1)


def features(history: torch.Tensor, destination: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple]:
    """Build the model inputs: step tokens (B, H+1, 13), goal token (B, 4), and the frame."""
    origin, cos, sin = frame_of(history)
    evader, evader_velocity = history[..., 0:3], history[..., 3:6]
    pursuer, pursuer_velocity = history[..., 6:9], history[..., 9:12]
    offset: torch.Tensor = pursuer - evader

    steps = torch.cat([
        rotate(evader - origin[:, None], cos, sin) / POSITION_SCALE,
        rotate(evader_velocity, cos, sin) / VELOCITY_SCALE,
        rotate(offset, cos, sin) / RELATIVE_SCALE,
        rotate(pursuer_velocity, cos, sin) / VELOCITY_SCALE,
        offset.norm(dim=-1, keepdim=True) / RELATIVE_SCALE,
    ], dim=-1)

    to_goal: torch.Tensor = destination - origin
    goal = torch.cat([rotate(to_goal, cos, sin) / GOAL_SCALE, to_goal.norm(dim=-1, keepdim=True) / GOAL_SCALE], dim=-1)
    return steps, goal, (origin, cos, sin)


def to_local(future: torch.Tensor, frame: tuple) -> torch.Tensor:
    origin, cos, sin = frame
    return rotate(future - origin[:, None], cos, sin) / POSITION_SCALE


def to_world(local: torch.Tensor, frame: tuple) -> torch.Tensor:
    """Back from the evader frame to world metres."""
    origin, cos, sin = frame
    return rotate(local * POSITION_SCALE, cos, sin, inverse=True) + origin[:, None, None]


def mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


class TrajectoryTransformer(nn.Module):
    def __init__(self, history_steps: int, future_steps: int, dt: float, modes: int = 3, d_model: int = 128,
                 heads: int = 4, encoder_layers: int = 3, decoder_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.future_steps, self.modes = future_steps, modes
        self.step_embed = mlp(STEP_FEATURES, d_model, d_model)
        self.goal_embed = mlp(GOAL_FEATURES, d_model, d_model)
        self.position = nn.Parameter(torch.zeros(history_steps + 2, d_model))
        nn.init.normal_(self.position, std=0.02)

        layer = dict(d_model=d_model, nhead=heads, dim_feedforward=4 * d_model, dropout=dropout,
                     batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer), encoder_layers,
                                             enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(modes, d_model) * 0.02)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), decoder_layers)
        self.norm = nn.LayerNorm(d_model)

        self.trajectory_head = mlp(d_model, 2 * d_model, future_steps * 3)
        self.scale_head = mlp(d_model, 2 * d_model, future_steps * 3)
        self.logit_head = mlp(d_model, d_model, 1)
        # Time ahead of each future step, pre-scaled so velocity * lead is already a scaled position.
        self.register_buffer("lead", torch.arange(1, future_steps + 1, dtype=torch.float32) * dt
                             * VELOCITY_SCALE / POSITION_SCALE, persistent=False)

    def forward(self, steps: torch.Tensor, goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns trajectories and Laplace scales (B, K, F, 3) in the evader frame, and logits (B, K)."""
        tokens = torch.cat([self.step_embed(steps), self.goal_embed(goal)[:, None]], dim=1) + self.position
        memory = self.encoder(tokens)
        query = self.norm(self.decoder(self.queries.expand(steps.shape[0], -1, -1), memory))

        batch = steps.shape[0]
        velocity = steps[:, -1, 3:6]
        constant_velocity = velocity[:, None, None, :] * self.lead[None, None, :, None]
        mean = constant_velocity + self.trajectory_head(query).view(batch, self.modes, self.future_steps, 3)
        scale = nn.functional.softplus(self.scale_head(query).view(batch, self.modes, self.future_steps, 3)) + MIN_SCALE
        return mean, scale, self.logit_head(query).squeeze(-1)


def winner_takes_all_loss(mean: torch.Tensor, scale: torch.Tensor, logits: torch.Tensor, target: torch.Tensor,
                          classification_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """NLL on the closest mode only, plus cross-entropy teaching the logits to pick it."""
    displacement = (mean - target[:, None]).norm(dim=-1).mean(dim=-1)          # (B, K)
    best = displacement.argmin(dim=1)
    rows = torch.arange(mean.shape[0], device=mean.device)
    chosen_mean, chosen_scale = mean[rows, best], scale[rows, best]

    nll = ((target - chosen_mean).abs() / chosen_scale + torch.log(2 * chosen_scale)).sum(dim=-1).mean()
    classification = nn.functional.cross_entropy(logits, best)
    loss = nll + classification_weight * classification
    return loss, {"nll": float(nll.detach()), "classification": float(classification.detach())}


def build_model(settings: dict, history_steps: int, future_steps: int, dt: float) -> TrajectoryTransformer:
    return TrajectoryTransformer(history_steps, future_steps, dt, **settings)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    return torch.device(name)


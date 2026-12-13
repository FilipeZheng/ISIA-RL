"""Action-mask-aware version of the A2C branch's CandidatePolicy.

Each of the ``width * 4`` hard-drop placements gets an independent score from a
shared MLP applied to its feature vector. Those scores are the categorical
logits. Sharing the scorer is what lets the model generalise across columns and
rotations instead of memorising 40 unrelated logits, while MaskablePPO still
removes illegal placements from the distribution.
"""
from torch import nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy


class MaskableCandidatePolicy(MaskableActorCriticPolicy):
    """Maskable policy whose action logits come from a per-candidate scorer."""

    def _build(self, lr_schedule):
        super()._build(lr_schedule)

        n_actions, n_features = self.observation_space.shape
        assert self.mlp_extractor.latent_dim_pi == n_actions * n_features, (
            "MaskableCandidatePolicy expects the flattened candidate matrix as "
            "the actor latent; use policy_kwargs=dict(net_arch=dict(pi=[], ...))."
        )

        self.action_net = nn.Sequential(
            nn.Unflatten(1, (n_actions, n_features)),
            nn.Linear(n_features, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
            nn.Flatten(start_dim=1),
        )

        # Keep the initial policy near-uniform, as in the A2C CandidatePolicy.
        nn.init.orthogonal_(self.action_net[-2].weight, gain=0.01)
        nn.init.zeros_(self.action_net[-2].bias)

        # Replacing action_net changed the parameter set, so rebuild the
        # optimizer that super()._build() created.
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy


class CandidatePolicy(ActorCriticPolicy):

    def _build(self, lr_schedule):

        super()._build(lr_schedule)

        n_actions, n_features = self.observation_space.shape

        assert self.mlp_extractor.latent_dim_pi == (
            n_actions * n_features
        )

        self.action_net = nn.Sequential(
            nn.Unflatten(1, (n_actions, n_features)),

            nn.Linear(n_features, 64),
            nn.Tanh(),

            nn.Linear(64, 32),
            nn.Tanh(),

            nn.Linear(32, 1),

            nn.Flatten(start_dim=1)
        )

        nn.init.orthogonal_(
            self.action_net[-2].weight,
            gain=0.01
        )

        nn.init.zeros_(
            self.action_net[-2].bias
        )

        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs
        )
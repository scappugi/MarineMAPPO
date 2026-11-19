
import numpy as np
import torch
import torch.nn.functional as F


class MAPPOTrainer:
    """
    Addestra un Actor condiviso e un Critic centralizzato.

    Non gestisce la simulazione:
    utilizza soltanto le esperienze raccolte
    nello SharedRolloutBuffer.
    """

    def __init__(
        self,
        actor,
        critic,
        actor_lr=3e-4,
        critic_lr=1e-3,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        ppo_epochs=3,
        batch_size=8,
        device="cpu"
    ):
        self.device = torch.device(device)

        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)

        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        # Ottimizzatori separati per Actor e Critic.
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=actor_lr
        )

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=critic_lr
        )

    def _to_tensor(self, array, dtype=torch.float32):
        """
        Converte un array NumPy in tensore PyTorch.
        """
        return torch.as_tensor(
            array,
            dtype=dtype,
            device=self.device
        )

    def update(self, buffer):
        """
        Esegue l'aggiornamento MAPPO.

        1. Calcola GAE.
        2. Aggiorna l'Actor con PPO.
        3. Aggiorna il Critic con MSE.
        4. Ripete per ppo_epochs.

        Non svuota il buffer.
        """

        if len(buffer) == 0:
            raise ValueError("Il rollout buffer è vuoto.")

        # Vantaggi e returns calcolati una sola volta
        # prima di aggiornare le reti.
        buffer.compute_gae()

        self.actor.train()
        self.critic.train()

        actor_losses = []
        critic_losses = []
        entropies = []

        # ----------------------------------------
        # Normalizzazione dei vantaggi
        # ----------------------------------------

        # Ogni robot riceve il vantaggio della squadra
        # relativo al proprio passo temporale.
        all_advantages = np.concatenate([
            np.full(
                len(step.actions),
                buffer.advantages[t],
                dtype=np.float32
            )
            for t, step in enumerate(buffer.steps)
        ])

        advantage_mean = all_advantages.mean()
        advantage_std = all_advantages.std()

        # ----------------------------------------
        # Epoche PPO
        # ----------------------------------------

        for epoch in range(self.ppo_epochs):

            # ====================================
            # 1. AGGIORNAMENTO ACTOR
            # ====================================

            for batch in buffer.actor_minibatches(
                batch_size=self.batch_size
            ):

                maps = self._to_tensor(batch["maps"])

                numeric = self._to_tensor(
                    batch["numeric"]
                )

                actions = self._to_tensor(
                    batch["actions"],
                    dtype=torch.long
                )

                old_log_probs = self._to_tensor(
                    batch["old_log_probs"]
                )

                advantages = self._to_tensor(
                    batch["advantages"]
                )

                # Normalizzazione con le statistiche
                # dell'intero rollout.
                advantages = (
                    advantages - advantage_mean
                ) / (advantage_std + 1e-8)

                # La rete attuale ricalcola le
                # log-probabilità delle vecchie azioni.
                new_log_probs, entropy = (
                    self.actor.evaluate_actions(
                        maps,
                        numeric,
                        actions
                    )
                )

                # Rapporto tra nuova e vecchia politica.
                ratios = torch.exp(
                    new_log_probs - old_log_probs
                )

                # Obiettivo PPO senza clipping.
                surrogate1 = ratios * advantages

                # Obiettivo PPO con clipping.
                surrogate2 = torch.clamp(
                    ratios,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon
                ) * advantages

                # Loss della politica.
                policy_loss = -torch.min(
                    surrogate1,
                    surrogate2
                ).mean()

                # Entropia media del minibatch.
                mean_entropy = entropy.mean()

                actor_loss = (
                    policy_loss
                    - self.entropy_coef * mean_entropy
                )

                # Aggiornamento dei pesi Actor.
                self.actor_optimizer.zero_grad()

                actor_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    self.max_grad_norm
                )

                self.actor_optimizer.step()

                actor_losses.append(actor_loss.item())
                entropies.append(mean_entropy.item())

            # ====================================
            # 2. AGGIORNAMENTO CRITIC
            # ====================================

            for batch in buffer.critic_minibatches(
                batch_size=self.batch_size
            ):

                maps = self._to_tensor(batch["maps"])

                numeric = self._to_tensor(
                    batch["numeric"]
                )

                returns = self._to_tensor(
                    batch["returns"]
                )

                # Stima attuale della value function.
                predicted_values = self.critic(
                    maps,
                    numeric
                )

                # Confronto con i target ricavati da GAE.
                critic_loss = F.mse_loss(
                    predicted_values,
                    returns
                )

                # Aggiornamento dei pesi Critic.
                self.critic_optimizer.zero_grad()

                critic_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    self.max_grad_norm
                )

                self.critic_optimizer.step()

                critic_losses.append(
                    critic_loss.item()
                )

        # ----------------------------------------
        # Metriche dell'aggiornamento
        # ----------------------------------------

        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropies)),
            "mean_reward": float(np.mean([
                step.reward for step in buffer.steps
            ])),
            "rollout_steps": len(buffer),
            "actor_samples": sum(
                len(step.actions)
                for step in buffer.steps
            )
        }

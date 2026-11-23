
import numpy as np
import torch

from src.dataset.catalog import MarineCatalog
from src.environment.marine_environment import MarineEnvironment

from src.agents.actor import (
    MarineActor,
    build_actor_observations
)

from src.agents.critic import (
    MarineCritic,
    build_critic_observation
)

from src.agents.shared_rollout_buffer import RolloutBuffer
from src.agents.mappo import MAPPOTrainer


def main():

    # ---------------------------------------
    # 1. Configurazione del primo test
    # ---------------------------------------

    torch.manual_seed(42)

    num_robots = 3
    total_steps = 4800
    rollout_size = 32

    # Temporaneamente vento nullo.
    # In seguito leggeremo il vento dello scenario.
    wind_u = 0.0
    wind_v = 0.0

    # ---------------------------------------
    # 2. Ambiente reale
    # ---------------------------------------

    catalog = MarineCatalog()
    scenario = catalog.get_scenario(13, "V0")

    env = MarineEnvironment(
        scenario=scenario,
        num_robots=num_robots,
        seed=42
    )

    # ---------------------------------------
    # 3. Reti e algoritmo MAPPO
    # ---------------------------------------

    # actor = MarineActor(backbone="small_cnn")
    actor = MarineActor(
        backbone="resnet18"
    )
    critic = MarineCritic()

    buffer = RolloutBuffer(
        capacity=rollout_size
    )

    trainer = MAPPOTrainer(
        actor=actor,
        critic=critic,
        ppo_epochs=3,
        batch_size=8,
        device="cpu"
    )

    episode_reward = 0.0
    episode_steps = 0
    episode_number = 1

    try:
        # #####################################
        #
        # robot_paths = {}
        #
        # #####################################


        # Inizio del primo episodio
        env.reset(start_time_seconds=12 * 3600)

        # #####################################
        # robot_paths = {
        #     robot.robot_id: [(robot.x, robot.y)]
        #     for robot in env.robots
        # }
        #
        # print(f"\n--- EPISODIO {episode_number} ---")
        # print("Posizioni iniziali:")
        #
        # for robot in env.robots:
        #     print(
        #         f"Robot {robot.robot_id}: "
        #         f"x={robot.x:.2f}, y={robot.y:.2f}"
        #     )
        # #####################################


        # ---------------------------------------
        # 4. Ciclo di addestramento
        # ---------------------------------------

        for step in range(total_steps):

            # A. Costruiamo gli input dell'Actor
            actor_obs = build_actor_observations(
                env, wind_u, wind_v
            )

            # Le mappe sono condivise
            actor_maps = actor_obs[0].maps

            # Ogni robot ha il proprio vettore numerico
            actor_numeric = np.stack([
                obs.numeric for obs in actor_obs
            ])

            # B. Costruiamo gli input del Critic
            critic_obs = build_critic_observation(
                env, wind_u, wind_v
            )

            critic_maps = critic_obs.maps
            critic_numeric = critic_obs.numeric

            # C. Convertiamo gli input in tensori
            maps_tensor = torch.from_numpy(
                actor_maps
            ).unsqueeze(0).expand(
                num_robots, -1, -1, -1
            )

            numeric_tensor = torch.from_numpy(
                actor_numeric
            )

            critic_maps_tensor = torch.from_numpy(
                critic_maps
            ).unsqueeze(0)

            critic_numeric_tensor = torch.from_numpy(
                critic_numeric
            ).unsqueeze(0)

            # D. L'Actor sceglie le azioni
            actions, log_probs = actor.act(
                maps_tensor,
                numeric_tensor
            )

            # E. Il Critic valuta lo stato attuale
            with torch.no_grad():
                value = critic(
                    critic_maps_tensor,
                    critic_numeric_tensor
                ).item()

            # F. Eseguiamo le azioni nell'ambiente
            observations, reward, terminated, truncated, info = (
                env.step(actions.tolist())
            )

            # #############################################
            # # Salviamo le nuove posizioni dopo ogni movimento
            # for robot in env.robots:
            #     robot_paths[robot.robot_id].append(
            #         (robot.x, robot.y)
            #     )
            #
            # # Stampa tutte le misurazioni sopra soglia
            # for robot, observation in zip(env.robots, observations):
            #
            #     detected = (
            #             observation.valid_mask
            #             & (observation.concentration > env.threshold)
            #     )
            #
            #     if np.any(detected):
            #
            #         x_detected = observation.x_grid[detected]
            #         y_detected = observation.y_grid[detected]
            #         c_detected = observation.concentration[detected]
            #
            #         print(f"\nRobot {robot.robot_id} in posizione: {robot.x}, {robot.y} ha rilevato inquinamento! ")
            #
            #         for x, y, concentration in zip(
            #                 x_detected,
            #                 y_detected,
            #                 c_detected
            #         ):
            #             print(
            #                 f"  x={x:.2f}, "
            #                 f"y={y:.2f}, "
            #                 f"concentrazione={concentration:.4f}"
            #             )
            #
            # #############################################

            # G. Valutiamo lo stato successivo
            if terminated:
                # Successo: l'episodio è finito.
                next_value = 0.0

            else:
                next_critic_obs = build_critic_observation(
                    env, wind_u, wind_v
                )

                with torch.no_grad():
                    next_value = critic(
                        torch.from_numpy(
                            next_critic_obs.maps
                        ).unsqueeze(0),

                        torch.from_numpy(
                            next_critic_obs.numeric
                        ).unsqueeze(0)
                    ).item()

            # H. Salviamo la transizione
            buffer.add(
                actor_maps=actor_maps,
                actor_numeric=actor_numeric,
                actions=actions.numpy(),
                log_probs=log_probs.numpy(),

                critic_maps=critic_maps,
                critic_numeric=critic_numeric,

                value=value,
                next_value=next_value,
                reward=reward,

                terminated=terminated,
                truncated=truncated
            )

            episode_reward += reward
            episode_steps += 1

            # I. Se l'episodio è finito, ripartiamo
            if terminated or truncated:

                print(
                    f"Episodio {episode_number}: "
                    f"passi={episode_steps}, "
                    f"reward={episode_reward:.2f}, "
                    f"successo={terminated}"
                )

                # if terminated:
                #     np.savez(
                #         f"episode_{episode_number}_paths.npz",
                #         **{
                #             f"robot_{robot_id}": np.array(path)
                #             for robot_id, path in robot_paths.items()
                #         },
                #         time_seconds=env.time_seconds
                #     )
                #
                #     print(
                #         f"Percorsi dell'episodio {episode_number} salvati!"
                #     )

                episode_number += 1
                episode_reward = 0.0
                episode_steps = 0

                env.reset(start_time_seconds=12 * 3600)

                # #################################
                #
                # #    Cancelliamo i percorsi precedenti e
                # #    inizializziamo quelli del nuovo episodio.
                # robot_paths = {
                #     robot.robot_id: [(robot.x, robot.y)]
                #     for robot in env.robots
                # }
                # print(f"\n--- EPISODIO {episode_number} ---")
                # print("Posizioni iniziali:")
                #
                # for robot in env.robots:
                #     print(
                #         f"Robot {robot.robot_id}: "
                #         f"x={robot.x:.2f}, y={robot.y:.2f}"
                #     )
                # #################################



            # J. Ogni 32 passi aggiorniamo le reti
            if len(buffer) == rollout_size:

                metrics = trainer.update(buffer)

                print(
                    f"\nAggiornamento MAPPO "
                    f"al passo {step + 1}"
                )

                print(
                    f"Actor loss: {metrics['actor_loss']:.4f}"
                )

                print(
                    f"Critic loss: {metrics['critic_loss']:.4f}"
                )

                print(
                    f"Entropia: {metrics['entropy']:.4f}\n"
                )

                buffer.reset()


        print("Test di addestramento completato!")

    finally:
        env.close()


if __name__ == "__main__":
    main()

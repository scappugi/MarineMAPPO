
import matplotlib

# Generazione video senza finestra grafica
matplotlib.use("Agg")

from src.visualization.replay import create_replay_video


def main():

    create_replay_video(
        episode_path="../../output/episodes/test_episode.npz",
        video_path="../../output/videos/test_episode.mp4",
        fps=15,
        frame_stride=1
    )


if __name__ == "__main__":
    main()

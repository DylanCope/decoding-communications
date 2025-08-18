# Decoding Communications with Partial Information

This repository contains the code and experiments for our research on decoding agent communications in multi-agent reinforcement learning environments. The work investigates how external observers can reconstruct environmental states by analysing the communication patterns between artificial agents.

## Paper Summary

How do we learn the meaning of a new language when we can’t see the full picture? Imagine an infant hearing adults talk — they catch fragments of sound and see parts of the world, but much of the context remains hidden. Traditional approaches to machine language acquisition assume full visibility of relevant information, but in reality communication often relies on private or unseen knowledge. This paper introduces the problem of decoding communication under *partial observability*, exploring how a learner can infer the hidden information that speakers rely on.

We formalise this as a cooperative multi-agent setting where speakers and listeners act rationally to achieve shared goals. By watching only their messages and actions, the learner must work backwards to reconstruct what hidden states the agents must have seen. For example, in a simple gridworld task, the speaker knows the goal location and sends a signal, while the listener navigates based on that signal. The learner never sees the private information, but can still infer it by *assuming both agents are behaving optimally*.

To study this systematically, in the paper we analyse the space of possible communication and environment-level strategies in decentralised partially observable Markov decision processes (Dec-POMDPs with communication). We introduce the notion of strategic equivalence classes, which capture when different signalling systems are functionally the same. This analysis clarifies when decoding is possible, and what assumptions are required.

Building on this, we present a learning-based algorithm — the state decoder — that combines a learned joint policy, a transition model, and a message-action encoder. In experiments, the decoder recovers hidden goals from sequences of messages and actions, even when direct observation is impossible.


## Citation

If you use this code in your research, please cite:

```bibtex
@article{cope2025decoding,
  title={Decoding Communications with Partial Information},
  author={Cope, Dylan and McBurney, Peter},
  journal={Proceedings of the 2025 Artificial Life Conference (ALIFE25)},
  year={2025}
}
```

## Repository Structure

```
.
├── poclaps/                          # Main package
│   ├── environments.py               # Environment definitions
│   ├── simple_gridworld_game.py      # Gridworld environment implementation
│   ├── rollout_fake_msgs.py          # Message rollout utilities
│   ├── models/                       # Neural network models
│   │   ├── bi_lstm.py                # Bidirectional LSTM models
│   │   └── scanned_rnn.py            # Scanned RNN implementations
│   ├── train/                        # Training utilities
│   │   ├── ppo.py                    # PPO training implementation
│   │   ├── losses.py                 # Loss functions
│   │   ├── metrics_cb.py             # Metrics callbacks
│   │   ├── wandb_cb.py               # Weights & Biases integration
│   │   └── ckpt_cb.py                # Checkpointing utilities
│   └── utils/                        # Utility functions
│       ├── hydra_utils.py            # Hydra configuration utilities
│       └── video.py                  # Video generation utilities
├── config/                           # Configuration files
│   ├── simple_gridworld_ppo.yaml     # PPO training configuration
│   └── hydra/                        # Hydra configuration
├── figures/                          # Generated figures and results
├── state_decoding_with_world_model.ipynb  # Main experimental notebook
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- JAX (for accelerated computation)
- CUDA-compatible GPU (recommended for training)

### Dependencies

Install the required packages using the provided requirements file:

```bash
pip install -r requirements.txt
```

Alternatively, install packages manually:

```bash
pip install jax[cuda] flax optax gymnax chex distrax
pip install pandas matplotlib seaborn jupyter
pip install wandb hydra-core tensorflow-probability
```

### Environment Setup

1. Clone the repository:
```bash
git clone https://github.com/DylanCope/decoding-communications.git
cd decoding-communications
```

2. Install in development mode:
```bash
pip install -e .
```

## Usage

### Training Agent Policies

First, train a PPO agent on the gridworld environment:

```bash
python train.py
```
And note the output directory where the trained model is saved (e.g. `outputs/2024-06-14/15-39-35/`).

### Running State Decoding Experiments

The main experimental pipeline is contained in the Jupyter notebook.
Open the notebook ad replace the string `outputs/2024-06-14/15-39-35/` with the path to your trained PPO model directory.

The notebook contains the complete experimental pipeline:

1. **Policy Loading**: Load pre-trained PPO agents
2. **Transition Model Training**: Train a world model to predict state transitions
3. **Communication Data Collection**: Generate sequences of agent actions and messages
4. **State Decoder Training**: Train the neural architecture to reconstruct states from communications
5. **Evaluation**: Analyse reconstruction accuracy and generate visualizations

### Configuration

Modify training parameters in `config/simple_gridworld_ppo.yaml`:

- `num_envs`: Number of parallel environments
- `total_timesteps`: Total training steps
- `learning_rate`: Learning rate for PPO
- `env_kwargs.grid_size`: Size of the gridworld (default: 5x5)

## Key Components

### Neural Architecture

The state decoding system consists of several key components:

- **Transition Model**: Predicts next environmental states given current states and actions
- **Message Encoder**: Processes sequences of agent messages using recurrent networks
- **Action-Message Encoder**: Jointly encodes action and message sequences
- **State Decoder**: Reconstructs environmental states from encoded communication patterns

### Environment

The experiments use a simple gridworld where:
- Agents navigate in a 5x5 grid
- Each agent has a goal location to reach
- Agents can communicate messages about their observations
- The environment provides structured observations of agent and goal positions

### Evaluation Metrics

- **Goal Prediction Accuracy**: How accurately the decoder predicts goal locations
- **Agent Position Accuracy**: How accurately the decoder predicts agent positions
- **Reconstruction Loss**: Action prediction loss during rollout simulation

## Results

The experiments demonstrate:
- Successful reconstruction of environmental states from communication patterns
- High accuracy in predicting goal locations from agent messages
- Effective learning of communication semantics without explicit supervision

Detailed results and visualizations are generated automatically when running the notebook.

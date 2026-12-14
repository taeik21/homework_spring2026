# Imitation Learning Report

## 1. MSE Policy

### 1.1 Training Curves

The following plots show the training average loss and evaluation mean reward of the MSE policy throughout training.

![MSE Policy Learning Curves](../results/mse/pava88u8_mse_learning_curves.png)

The training loss represents the average MSE between the predicted action chunks and the expert action chunks. The evaluation mean reward measures the policy's performance in the Push-T environment.

The training loss consistently decreases throughout training, indicating that the policy progressively learns to imitate the expert actions. The evaluation reward generally improves as training progresses, reaching its peak at approximately 60,000 training steps. However, the reward slightly decreases toward the end of training.

### 1.2 MLP Architecture

The MSE policy uses a Multi-Layer Perceptron (MLP) to predict action chunks directly from the current state.

The network architecture is as follows:

- **Input:** Current state vector.
- **Hidden layers:** 3 fully connected layers, each with 256 units.
- **Activation function:** ReLU after each hidden layer.
- **Output layer:** A fully connected layer that outputs `chunk_size × action_dim` values.
- **Output shape:** The predicted output is reshaped into `(batch_size, chunk_size, action_dim)`.

The network is trained using a mean squared error objective between the predicted action chunks and the expert action chunks.

### 1.3 Discussion

Although the training loss consistently decreases, the evaluation reward does not increase monotonically. This indicates that reducing the prediction error on the training data does not necessarily lead to better task performance in the environment.

In particular, the evaluation reward reaches its highest value at approximately 60,000 training steps and decreases slightly afterward. This may be due to differences between imitation performance on the training data and actual task execution, as well as variations across evaluation episodes.

Therefore, the final checkpoint does not necessarily represent the best-performing policy. Selecting a checkpoint based on evaluation performance can be more appropriate than relying solely on the training loss.

---

## 2. Flow Matching Policy

### 2.1 Training Curves

The following plots show the training average loss and evaluation mean reward of the Flow Matching policy throughout training.

![Flow Matching Policy Learning Curves](../results/flow/jt6rgzh8_flow_learning_curves.png)

The training loss measures the difference between the predicted velocity field and the target velocity. The evaluation mean reward measures the policy's performance in the Push-T environment.

The training loss consistently decreases throughout training, indicating that the model progressively learns the target velocity field. The evaluation reward also generally improves, reaching its peak at approximately 70,000 training steps. Similar to the MSE policy, the reward decreases slightly in the final evaluation.

### 2.2 Discussion

The Flow Matching policy achieves a higher evaluation reward than the MSE policy in this experiment, even though its training loss has a considerably larger numerical value.

This is because the two policies optimize different objectives. The MSE policy minimizes the prediction error between its predicted actions and expert actions, whereas the Flow Matching policy minimizes the error between its predicted velocity and the target velocity.

This demonstrates that a lower training loss does not necessarily indicate better task performance. Evaluation reward provides a more direct measure of how effectively the learned policy performs the task in the environment.

### 2.3 Qualitative Comparison with the MSE Policy

The rollout videos show a clear difference in how the two policies perform as training progresses.

#### At 10,000 training steps
The MSE policy already performs relatively well. In several of the five evaluation episodes, the T-shaped object approaches the target position, and in some cases, it nearly reaches the desired configuration. In contrast, the Flow Matching policy fails to bring the object close to the target in any of the five episodes.

#### At 30,000 training steps
By 30,000 steps, the Flow Matching policy also starts producing episodes in which the object nearly matches the target configuration.

#### At 50,000 training steps
A noticeable change occurs from 50,000 steps onward. The Flow Matching policy demonstrates better overall task performance: in the five observed episodes, four successfully reach the target configuration, while the remaining episode brings the object close to the target. Meanwhile, the MSE policy still exhibits occasional failures, including an episode in which the object moves significantly away from the target.

#### Movement Patterns and Corrective Behaviors
The two policies also exhibit different movement patterns. The MSE policy tends to operate within a relatively limited area and shows less noticeable corrective behavior when the object deviates from the target. 

In contrast, the Flow Matching policy explores a wider area around the T-shaped object and makes more varied positional adjustments, allowing it to better correct the object's position.

#### Potential Benefits of Modeling Multi-modal Action Distributions

One possible explanation for the Flow Matching policy's more flexible behavior is its ability to model multi-modal action distributions.

In the Push-T task, multiple valid action strategies may lead to the same target configuration. For example, the agent may approach the object from different directions or apply different pushing strategies to adjust its position.

The MSE policy directly predicts expert actions by minimizing their squared prediction error. When different expert actions are associated with similar states, this regression objective can encourage the model to predict an average action. However, such an average action may not correspond to an effective manipulation strategy.

In contrast, the Flow Matching policy learns a conditional generative process that transforms Gaussian noise into action chunks. By conditioning the generated actions on both the current state and the noise input, it can represent a more diverse distribution of possible actions rather than directly predicting a single average action.

It may help explain why the Flow Matching policy exhibits more varied movement patterns and more effective corrective behaviors in the rollout videos.

#### Overall Comparison
Overall, the MSE policy learns to imitate the expert behavior relatively quickly, achieving better results during the early stages of training. However, the Flow Matching policy gradually improves and demonstrates more accurate and flexible object manipulation in the later stages. 

These observations suggest that the Flow Matching policy may benefit from its ability to model diverse action patterns, enabling more flexible object manipulation and corrective behaviors for completing the Push-T task.
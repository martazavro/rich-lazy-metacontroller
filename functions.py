import jax.numpy as jnp
from jax import jit, vmap, value_and_grad
import numpy as np
from utils import Options
import matplotlib.pyplot as plt


@jit
def predict(W1, W2, x):
    return jnp.dot(W2, jnp.dot(W1, x))

@jit
def batch_predict(W1, W2, input_batch):
    return vmap(predict, in_axes=(None, None, 0))(W1, W2, input_batch)

@jit
def loss_fn(W1, W2, input_batch, output_batch, reg_coef):
    preds = batch_predict(W1, W2, input_batch)
    mse_loss = jnp.mean(jnp.sum((preds - output_batch) ** 2, axis=1)) / 2
    reg_loss = reg_coef / 2 * (jnp.sum(W1 ** 2) + jnp.sum(W2 ** 2))
    total_loss = mse_loss + reg_loss
    return total_loss

@jit
def dW_batch(W1, W2, input_batch, output_batch, reg_coef):
    loss, grads = value_and_grad(loss_fn, argnums=(0, 1))(W1, W2, input_batch, output_batch, reg_coef)
    dW1 = -grads[0]
    dW2 = -grads[1]
    return loss, dW1, dW2

@jit
def loss_eq(W1, W2, input_cov, input_output_cov, output_cov, reg_coef):
    first_term = 0.5 * jnp.trace(output_cov)
    second_term = -jnp.trace(W1.T @ W2.T @ input_output_cov)
    third_term = 0.5 * jnp.trace(W2 @ W1 @ input_cov @ W1.T @ W2.T)
    reg_term = reg_coef / 2 * (jnp.sum(W1 ** 2) + jnp.sum(W2 ** 2))
    loss = (first_term + second_term + third_term)/W1.shape[1] + reg_term
    return loss

@jit
def eq_dW1(W1, W2, input_cov, input_output_cov, reg_coef):
    dW1 = W2.T @ (input_output_cov - W2 @ W1 @ input_cov) / W1.shape[1] - reg_coef * W1  # Normalized by number of possible inputs
    return dW1

@jit
def eq_dW2(W1, W2, input_cov, input_output_cov, reg_coef):
    dW2 = (input_output_cov - W2 @ W1 @ input_cov) @ W1.T / W1.shape[1] - reg_coef * W2  # Normalized by number of possible inputs
    return dW2


def run_training(W1_0, W2_0, input_cov, input_output_cov, output_cov,
                 learning_rate=0.05, reg_coef=0.05, num_iterations=1500, batch_size=128):
    # Equations
    results = Options()

    eq_loss = []
    eq_W1_gradients = []
    eq_W2_gradients = []
    # Numerics
    num_loss = []
    num_W1_gradients = []
    num_W2_gradients = []
    # Equation weights
    W1_eq_list = []
    W2_eq_list = []

    # Numeric weights
    W1s = []
    W2s = []
    eq_W1 = np.copy(W1_0)
    eq_W2 = np.copy(W2_0)
    num_W1 = np.copy(W1_0)
    num_W2 = np.copy(W2_0)

    for i in range(num_iterations):
        # Equations
        e_loss = loss_eq(eq_W1, eq_W2, input_cov, input_output_cov, output_cov, reg_coef)
        dW1_eq = eq_dW1(eq_W1, eq_W2, input_cov, input_output_cov, reg_coef)
        dW2_eq = eq_dW2(eq_W1, eq_W2, input_cov, input_output_cov, reg_coef)
        eq_W1 += learning_rate * dW1_eq
        eq_W2 += learning_rate * dW2_eq
        eq_loss.append(np.array(e_loss))
        eq_W1_gradients.append(np.array(dW1_eq))
        eq_W2_gradients.append(np.array(dW2_eq))
        W1_eq_list.append(np.array(eq_W1))
        W2_eq_list.append(np.array(eq_W2))

        # Numerics
        batch_indexes = np.random.choice(np.arange(input_cov.shape[0]), batch_size, replace=True)
        batch_x = input_cov[batch_indexes, :]
        batch_y = input_output_cov.T[batch_indexes, :]
        n_loss, dW1_num, dW2_num = dW_batch(num_W1, num_W2, batch_x, batch_y, reg_coef)
        num_W1 += learning_rate * dW1_num
        num_W2 += learning_rate * dW2_num
        num_loss.append(np.array(n_loss))
        num_W1_gradients.append(np.array(dW1_num))
        num_W2_gradients.append(np.array(dW2_num))
        W1s.append(np.array(num_W1))
        W2s.append(np.array(num_W2))

    results.eq_loss = np.array(eq_loss)
    results.num_loss = np.array(num_loss)
    results.W1_num_list = np.array(W1s)
    results.W2_num_list = np.array(W2s)
    results.W1_eq_list = np.array(W1_eq_list)
    results.W2_eq_list = np.array(W2_eq_list)
    results.eq_W1_gradients = np.array(eq_W1_gradients)
    results.eq_W2_gradients = np.array(eq_W2_gradients)
    results.num_W1_gradients = np.array(num_W1_gradients)
    results.num_W2_gradients = np.array(num_W2_gradients)

    return results


def training_summary_plot(results, options):
    flatten_W1_num = results.W1_num_list.reshape(options.num_iterations, -1)
    flatten_W2_num = results.W2_num_list.reshape(options.num_iterations, -1)
    flatten_W1_eq = results.W1_eq_list.reshape(options.num_iterations, -1)
    flatten_W2_eq = results.W2_eq_list.reshape(options.num_iterations, -1)
    flatten_eq_gradients = results.eq_W1_gradients.reshape(options.num_iterations, -1), results.eq_W2_gradients.reshape(options.num_iterations, -1)
    flatten_num_gradients = results.num_W1_gradients.reshape(options.num_iterations, -1), results.num_W2_gradients.reshape(options.num_iterations, -1)

    f, ax = plt.subplots(2, 3, figsize=(12, 6))
    ax = ax.flatten()
    ax[0].plot(results.num_loss, label='Num Loss', linestyle='dashed')
    ax[0].plot(results.eq_loss, label='Eq Loss')
    ax[0].set_xlabel('Iteration')
    ax[0].set_ylabel('Loss')
    ax[0].legend(frameon=False)

    plot_n_weights = 10
    random_weight_indexes = np.random.choice(flatten_W1_num.shape[1], plot_n_weights, replace=False)

    plot_index = 1
    for i in random_weight_indexes:
        ax[plot_index].plot(flatten_W1_eq[:, i], label='Eq ' + str(i), color=f'C{i}')
        ax[plot_index].plot(flatten_W1_num[:, i], linestyle='dashed', label='Num ' + str(i), color=f'C{i}')
    ax[plot_index].set_xlabel('Iteration')
    ax[plot_index].set_ylabel('W1')

    plot_index = 2
    random_weight_indexes = np.random.choice(flatten_W2_num.shape[1], plot_n_weights, replace=False)
    for i in random_weight_indexes:
        ax[plot_index].plot(flatten_W2_eq[:, i], label='Eq ' + str(i), color=f'C{i}')
        ax[plot_index].plot(flatten_W2_num[:, i], linestyle='dashed', label='Num ' + str(i), color=f'C{i}')
    ax[plot_index].set_xlabel('Iteration')
    ax[plot_index].set_ylabel('W2')

    plot_index = 3
    est_average_output = []
    hierarchy_level = np.array([3.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    for i in range(options.num_iterations):
        W1 = results.W1_eq_list[i]
        W2 = results.W2_eq_list[i]
        avg_output = W2 @ W1 @ options.input_cov
        avg_output = np.mean(0.5 * (options.input_output_cov - avg_output) ** 2, axis=1) + hierarchy_level
        est_average_output.append(avg_output)
    est_average_output = np.stack(est_average_output)

    for i in range(options.output_size):
        ax[plot_index].plot(est_average_output[:, i])
    ax[plot_index].set_xlabel('Iteration')
    ax[plot_index].set_ylabel(r'1/2 * (True - Predicted Output)^2')
    for i, av_out in enumerate(hierarchy_level):
        ax[plot_index].axhline(av_out, linestyle='dashed', color='k', label='hierarchy level' if i == 0 else None)
    ax[plot_index].legend(frameon=False)

    plot_index = 4
    num_W1_g_norm = np.linalg.norm(results.num_W1_gradients, axis=1)/np.sqrt(results.num_W1_gradients.shape[1])
    eq_W1_g_norm = np.linalg.norm(results.eq_W1_gradients, axis=1)/np.sqrt(results.eq_W1_gradients.shape[1])
    num_W2_g_norm = np.linalg.norm(results.num_W2_gradients, axis=1)/np.sqrt(results.num_W2_gradients.shape[1])
    eq_W2_g_norm = np.linalg.norm(results.eq_W2_gradients, axis=1)/np.sqrt(results.eq_W2_gradients.shape[1])
    ax[plot_index].plot(num_W1_g_norm[:, 0], label='Num dW1 norm', linestyle='dashed')
    ax[plot_index].plot(eq_W1_g_norm[:, 0], label='Eq dW1 norm')
    ax[plot_index].set_xlabel('Iteration')
    ax[plot_index].set_ylabel('Gradient Norm W1')

    plot_index = 5
    ax[plot_index].plot(num_W2_g_norm[:, 0], label='Num dW2 norm', linestyle='dashed')
    ax[plot_index].plot(eq_W2_g_norm[:, 0], label='Eq dW2 norm')
    ax[plot_index].set_xlabel('Iteration')
    ax[plot_index].set_ylabel('Gradient Norm W2')

    plt.tight_layout()
    plt.show()


def neural_activity_evolution(results, options):
    f, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax = ax.flatten()
    time_points = np.arange(options.num_iterations)
    all_activity_W1 = []
    all_activity_W2 = []
    for t in time_points:
        W1_eq = results.W1_eq_list[t]
        #hidden_activity = W1_eq @ options.input_cov
        all_activity_W1.append(W1_eq.flatten())
        W2_eq = results.W2_eq_list[t]
        all_activity_W2.append(W2_eq.flatten())
    all_activity_W1 = np.stack(all_activity_W1).T
    all_activity_W2 = np.stack(all_activity_W2).T

    im = ax[0].imshow(all_activity_W1, aspect='auto', cmap='viridis', interpolation='none')
    # Add a colorbar
    plt.colorbar(im, ax=ax[0])
    ax[0].set_xlabel('Training Iteration')
    ax[0].set_ylabel('W1 index')

    im = ax[1].imshow(all_activity_W2, aspect='auto', cmap='viridis', interpolation='none')
    # Add a colorbar
    plt.colorbar(im, ax=ax[1])
    ax[1].set_xlabel('Training Iteration')
    ax[1].set_ylabel('W2 index')

    plt.tight_layout()
    plt.show()
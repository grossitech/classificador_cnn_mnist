# MNIST Digit Classifier with CNN in Keras

![Language](https://img.shields.io/badge/Language-Python-yellow.svg)
![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%2F%20Keras-orange.svg)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-lightgrey.svg)

> 📌 This is the English version of the README.  
> Você também pode ler a versão em português aqui: [README.pt-br.md](README.pt-br.md)


---

## 📖 About the Project

This project implements a **Convolutional Neural Network (CNN)** using TensorFlow and Keras for the classic task of classifying handwritten digits from the **MNIST** dataset. The script covers the entire pipeline of a Deep Learning project, including:

1.  Loading and preprocessing the data.
2.  Defining and building the CNN architecture.
3.  Compiling and training the model.
4.  Visualizing the model's performance (accuracy) across epochs.

---

## 💾 Dataset

**MNIST** is one of the most famous datasets for an introduction to computer vision problems. It consists of:
* **70,000 images** of handwritten digits from 0 to 9.
* Grayscale images with a resolution of **28x28 pixels**.
* The set is already divided into **60,000 images for training** and **10,000 for testing**.

The script performs the necessary preprocessing, including normalizing pixel values to the [0, 1] range and converting the labels to the *one-hot encoding* format.

---

## 🧠 Model Architecture

The model is a **Sequential Convolutional Neural Network** built with the following layers:

1.  **`Conv2D` (32 filters, 5x5 kernel):** First convolutional layer to extract initial features, such as edges and strokes.
2.  **`Conv2D` (64 filters, 5x5 kernel):** Second convolutional layer to learn more complex features from the features of the previous layer.
3.  **`MaxPooling2D` (2x2 pool):** Reduces the dimensionality of the feature map, making the model more robust to small variations and translations in the digits.
4.  **`Dropout` (rate of 0.25):** Regularization layer to prevent overfitting by randomly "turning off" 25% of the neurons during training.
5.  **`Flatten`:** Transforms the 2D feature map into a 1D vector to be processed by the dense layers.
6.  **`Dense` (128 neurons, ReLU activation):** Fully connected layer that learns non-linear combinations of the extracted features.
7.  **`Dropout` (rate of 0.5):** A second Dropout layer with a higher rate for stronger regularization before the output layer.
8.  **`Dense` (10 neurons, Softmax activation):** The output layer, which produces a probability distribution over the 10 digit classes (0 to 9).

### Keras Summary

| Layer (type) | Output Shape | Param # |
| :--- | :--- | :--- |
| **conv2d** (Conv2D) | (None, 28, 28, 32) | 832 |
| **conv2d_1** (Conv2D) | (None, 28, 28, 64) | 51264 |
| **max_pooling2d** (MaxPooling2D) | (None, 14, 14, 64) | 0 |
| **dropout** (Dropout) | (None, 14, 14, 64) | 0 |
| **flatten** (Flatten) | (None, 12544) | 0 |
| **dense** (Dense) | (None, 128) | 1605760 |
| **dropout_1** (Dropout) | (None, 128) | 0 |
| **dense_1** (Dense) | (None, 10) | 1290 |

---
**Total params:** 1,659,146
**Trainable params:** 1,659,146
**Non-trainable params:** 0
---

## 🚀 Technologies Used

* **Python 3**
* **TensorFlow**
* **Keras** (High-level API for TensorFlow)
* **Matplotlib** (for visualizing the results)

---

## ⚙️ How to Run

1.  **Clone the repository (or download the `.py` file):**
    ```bash
    git clone [YOUR-REPOSITORY-URL]
    cd [YOUR-REPOSITORY-NAME]
    ```

2.  **Install the dependencies:**
    ```bash
    pip install tensorflow matplotlib
    ```

3.  **Execute the script:**
    ```bash
    python classificador_cnn_mnist.py
    ```

---

## 📈 Results

At the end of the execution, the script will display the training log in the terminal, showing the evolution of accuracy and loss for each epoch. Finally, a plot will be generated and displayed, comparing the **training accuracy** and the **validation accuracy**, allowing for a visual analysis of the model's learning and overfitting.

Example:

![Accuracy Chart](accuracy_chart_example.png)

## 👨‍💻 Author

<img 
  align=left 
  margin=10 
  width=80 
  src="https://avatars.githubusercontent.com/u/188269406"
/>
<p>&nbsp&nbsp&nbsp&nbspLuciano Grossi<br/><br/>
    &nbsp&nbsp&nbsp
    <a href="https://github.com/grossitech"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"></a>
    <a href="https://twitter.com/lucianogrossi"><img src="https://img.shields.io/badge/Twitter-1DA1F2?style=for-the-badge&logo=twitter&logoColor=white" alt="Twitter"></a>
    <a href="https://www.linkedin.com/in/lucianogrossi"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"></a>
</p>

---

## 📜 License

This project is under the MIT License. See the [LICENSE](LICENSE) file for more details.

## 👨‍💻 Author

<img 
  align=left 
  margin=10 
  width=80 
  src="https://avatars.githubusercontent.com/u/188269406"
/>
<p>&nbsp&nbsp&nbsp&nbspLuciano Grossi<br/><br/>
    &nbsp&nbsp&nbsp
    <a href="https://github.com/grossitech"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"></a>
    <a href="https://twitter.com/lucianogrossi"><img src="https://img.shields.io/badge/Twitter-1DA1F2?style=for-the-badge&logo=twitter&logoColor=white" alt="Twitter"></a>
    <a href="https://www.linkedin.com/in/lucianogrossi"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"></a>
</p>

---

## 📜 License

This project is under the MIT License. See the [LICENSE](LICENSE) file for more details.
# Classificador de Dígitos MNIST com CNN em Keras

![Linguagem](https://img.shields.io/badge/Linguagem-Python-yellow.svg)
![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%2F%20Keras-orange.svg)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-lightgrey.svg)

---

## 📖 Sobre o Projeto

Este projeto implementa uma **Rede Neural Convolucional (CNN)** utilizando TensorFlow e Keras para a tarefa clássica de classificação de dígitos manuscritos do dataset **MNIST**. O script cobre todo o pipeline de um projeto de Deep Learning, incluindo:

1.  Carregamento e pré-processamento dos dados.
2.  Definição e construção da arquitetura da CNN.
3.  Compilação e treinamento do modelo.
4.  Visualização da performance (acurácia) do modelo ao longo das épocas.

---

## 💾 Dataset

O **MNIST** é um dos datasets mais famosos para introdução a problemas de visão computacional. Ele consiste em:
* **70.000 imagens** de dígitos manuscritos de 0 a 9.
* Imagens em tons de cinza com resolução de **28x28 pixels**.
* O conjunto já é dividido em **60.000 imagens para treinamento** e **10.000 para teste**.

O script realiza o pré-processamento necessário, incluindo a normalização dos pixels para o intervalo [0, 1] e a conversão dos rótulos para o formato *one-hot encoding*.

---

## 🧠 Arquitetura do Modelo

O modelo é uma **Rede Neural Convolucional Sequencial** construída com as seguintes camadas:

1.  **`Conv2D` (32 filtros, kernel 5x5):** Primeira camada convolucional para extrair características iniciais, como bordas e traços.
2.  **`Conv2D` (64 filtros, kernel 5x5):** Segunda camada convolucional para aprender características mais complexas a partir das features da camada anterior.
3.  **`MaxPooling2D` (pool 2x2):** Reduz a dimensionalidade do mapa de características, tornando o modelo mais robusto a pequenas variações e translações nos dígitos.
4.  **`Dropout` (taxa de 0.25):** Camada de regularização para prevenir overfitting, "desligando" aleatoriamente 25% dos neurônios durante o treinamento.
5.  **`Flatten`:** Transforma o mapa de características 2D em um vetor 1D para ser processado pelas camadas densas.
6.  **`Dense` (128 neurônios, ativação ReLU):** Camada totalmente conectada que aprende combinações não-lineares das características extraídas.
7.  **`Dropout` (taxa de 0.5):** Uma segunda camada de Dropout com uma taxa maior para uma regularização mais forte antes da camada de saída.
8.  **`Dense` (10 neurônios, ativação Softmax):** A camada de saída, que produz uma distribuição de probabilidade sobre as 10 classes de dígitos (0 a 9).

### Resumo do Keras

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

---

## 🚀 Tecnologias Utilizadas

* **Python 3**
* **TensorFlow**
* **Keras** (API de alto nível do TensorFlow)
* **Matplotlib** (para visualização dos resultados)

---

## ⚙️ Como Executar

1.  **Clone o repositório (ou baixe o arquivo `.py`):**
    ```bash
    git clone [URL-DO-SEU-REPOSITORIO]
    cd [NOME-DO-SEU-REPOSITORIO]
    ```

2.  **Instale as dependências:**
    ```bash
    pip install tensorflow matplotlib
    ```

3.  **Execute o script:**
    ```bash
    python classificador_cnn_mnist.py
    ```

---

## 📈 Resultados

Ao final da execução, o script exibirá o log de treinamento no terminal, mostrando a evolução da acurácia e da perda a cada época. Por fim, será gerado e exibido um gráfico comparando a **acurácia de treinamento** e a **acurácia de validação**, permitindo uma análise visual sobre o aprendizado e o overfitting do modelo.

Exemplo:

![Gráfico de Acurácia](accuracy_chart_example.png)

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

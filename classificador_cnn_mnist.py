# ----------------------------------------------------------------------------------
# OBJETIVO DO CÓDIGO:
# Este script constrói, treina e avalia uma Rede Neural Convolucional (CNN)
# para a tarefa de classificação de dígitos manuscritos utilizando o dataset MNIST.
# O processo inclui:
# 1. Carregamento e pré-processamento dos dados.
# 2. Definição da arquitetura da CNN.
# 3. Compilação e treinamento do modelo.
# 4. Visualização da performance (acurácia) do modelo ao longo das épocas.
# ----------------------------------------------------------------------------------

# === 1. IMPORTAÇÃO DAS BIBLIOTECAS ===
# Importa as ferramentas necessárias do TensorFlow/Keras para construir o modelo,
# carregar o dataset e utilitários.
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
# Importa a biblioteca para gerar os gráficos
import matplotlib.pyplot as plt


# === 2. CARREGAMENTO E PRÉ-PROCESSAMENTO DOS DADOS ===

# Carrega o dataset MNIST, que já vem dividido em conjuntos de treino e teste.
# x_train/x_test contém as imagens (pixels).
# y_train/y_test contém os rótulos (o dígito que a imagem representa).
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Reformata as imagens para o formato que a CNN espera: (amostras, altura, largura, canais_de_cor).
# Adicionamos '1' no final para indicar que as imagens estão em escala de cinza.
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# Normaliza os valores dos pixels. Originalmente, eles vão de 0 a 255.
# Dividindo por 255, os valores passam a ficar no intervalo de 0 a 1.
# Isso ajuda o modelo a convergir mais rápido e de forma mais estável.
x_train = x_train / 255.0
x_test = x_test / 255.0

# Converte os rótulos (y_train, y_test) para o formato "one-hot encoding".
# Exemplo: o rótulo '5' se transforma em um vetor [0, 0, 0, 0, 0, 1, 0, 0, 0, 0].
# Isso é necessário porque estamos usando a função de perda 'categorical_crossentropy'.
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)


# === 3. CONSTRUÇÃO DA ARQUITETURA DA CNN ===

# Inicializa um modelo sequencial, que é uma pilha linear de camadas.
model = Sequential()

# Adiciona a primeira camada de convolução para extrair características das imagens.
# 32: número de filtros. (5,5): tamanho do filtro. 'relu': função de ativação.
model.add(Conv2D(32, (5,5), activation='relu', padding='same', input_shape=(28, 28, 1)))

# Adiciona a segunda camada de convolução para aprender características mais complexas.
model.add(Conv2D(64, (5,5), activation='relu', padding='same'))

# Adiciona uma camada de Max Pooling para reduzir a dimensão espacial,
# tornando o modelo mais robusto a pequenas variações na imagem.
model.add(MaxPooling2D(pool_size=(2,2)))

# Adiciona uma camada de Dropout para regularização. Ele "desliga" aleatoriamente
# 25% dos neurônios durante o treino para evitar que o modelo decore os dados (overfitting).
model.add(Dropout(0.25))

# Achata (transforma em um vetor 1D) a saída da camada anterior para que ela
# possa ser conectada às camadas densas (fully connected).
model.add(Flatten())

# Adiciona uma camada densa com 128 neurônios para aprender combinações das características extraídas.
model.add(Dense(128, activation='relu'))

# Adiciona mais uma camada de Dropout com uma taxa maior (50%).
model.add(Dropout(0.5))

# Adiciona a camada de saída.
# 10 neurônios, um para cada dígito (0 a 9).
# 'softmax': função de ativação que transforma a saída em uma distribuição de probabilidade.
model.add(Dense(10, activation='softmax'))


# === 4. COMPILAÇÃO DO MODELO ===

# Configura o processo de aprendizado do modelo.
# loss: função para calcular o erro do modelo.
# optimizer: algoritmo para ajustar os pesos do modelo (Adam é uma escolha robusta).
# metrics: métrica para avaliar a performance (neste caso, a acurácia).
model.compile(loss='categorical_crossentropy', optimizer=Adam(), metrics=['accuracy'])

# Imprime um resumo da arquitetura do modelo.
print(model.summary())

# Configura um "callback" para reduzir a taxa de aprendizado ('learning rate')
# caso a acurácia no conjunto de validação não melhore por 3 épocas ('patience').
# Isso ajuda a refinar o treinamento quando o modelo está próximo de uma boa solução.
learning_rate_reduction = ReduceLROnPlateau(monitor='val_accuracy',
                                              patience=3,
                                              verbose=1,
                                              factor=0.5,
                                              mode='max',
                                              min_lr=0.00001)


# === 5. TREINAMENTO DO MODELO ===

# Define os parâmetros de treinamento.
batch_size = 32 # Número de amostras por atualização de gradiente.
epochs = 5      # Número de vezes que o modelo verá o dataset de treino completo.

# Inicia o treinamento do modelo.
# validation_split=0.2: reserva 20% dos dados de treino para validação a cada época.
# callbacks: aplica a função de redução de learning rate durante o treino.
# O histórico do treinamento (perda, acurácia) é salvo na variável 'history'.
history = model.fit(x_train,
                    y_train,
                    batch_size=batch_size,
                    epochs=epochs,
                    validation_split=0.2,
                    verbose=1,
                    callbacks=[learning_rate_reduction])


# === 6. VISUALIZAÇÃO DOS RESULTADOS ===

# Extrai os dados de acurácia de treino e validação do histórico.
history_dict = history.history
acc = history_dict['accuracy']
val_acc = history_dict['val_accuracy']
range_epochs = range(1, len(acc) + 1)

# Cria o gráfico para visualizar a performance.
plt.style.use('default')
accuracy_val = plt.plot(range_epochs, val_acc, label='Acurácia no conjunto de validação')
accuracy_train = plt.plot(range_epochs, acc, label='Acurácia no conjunto de treino', color="r")

# Configurações do gráfico.
plt.setp(accuracy_val, linewidth=2.0)
plt.setp(accuracy_train, linewidth=2.0)
plt.xlabel('Épocas')
plt.ylabel('Acurácia')
plt.title('Acurácia de Treino e Validação por Época')
plt.legend(loc="lower right")

# Exibe o gráfico.
plt.show()
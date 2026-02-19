
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K

class MotifAttentionLayer(layers.Layer):
    """
    Self-Attention Layer to highlight important motif regions.
    """
    def __init__(self, **kwargs):
        super(MotifAttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1), initializer="normal")
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1), initializer="zeros")
        super(MotifAttentionLayer, self).build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        return K.sum(output, axis=1), a

def build_cnn_attention_model(input_length, num_features=4):
    """
    Builds a CNN-Attention model.
    """
    inputs = layers.Input(shape=(input_length, num_features))
    
    # 1. Convolutional Layer (Motif Detector)
    # Filters=32, Kernel Size=10 (matching motif length approx)
    x = layers.Conv1D(filters=32, kernel_size=10, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling1D(pool_size=4)(x)
    x = layers.Dropout(0.2)(x)
    
    # 2. Attention Layer (Explainability)
    # Returns the context vector and the attention weights
    context, attention_weights = MotifAttentionLayer()(x)
    
    # 3. Dense Classifier
    x = layers.Dense(16, activation='relu')(context)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    # Create model that outputs prediction AND attention weights
    model = models.Model(inputs=inputs, outputs=[outputs, attention_weights])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    model = build_cnn_attention_model(1000, 4)
    model.summary()

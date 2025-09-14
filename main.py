import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic data (replace with your actual dataset loading)
num_samples = 100
img_height, img_width = 28, 28
num_classes = 5  # e.g., shirt, pants, dress, shoes, jacket

X_train = np.random.rand(num_samples, img_height, img_width, 1)
y_train = np.random.randint(0, num_classes, num_samples)
X_test = np.random.rand(20, img_height, img_width, 1)
y_test = np.random.randint(0, num_classes, 20)

# Define the model
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 1)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train the model (reduce epochs for faster execution in this example)
model.fit(X_train, y_train, epochs=2, validation_data=(X_test, y_test))

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

#Plot a sample image and prediction (Illustrative)
sample_index = 0
sample_image = X_test[sample_index]
prediction = model.predict(np.expand_dims(sample_image, axis=0))
predicted_class = np.argmax(prediction)

plt.imshow(sample_image.reshape(img_height, img_width), cmap='gray')
plt.title(f"Predicted Class: {predicted_class}")
plt.show()

#Error Handling for potential issues during model training and prediction.
try:
    model.fit(X_train, y_train, epochs=2, validation_data=(X_test, y_test))
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
except Exception as e:
    print(f"An error occurred: {e}")
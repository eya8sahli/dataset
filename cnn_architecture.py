"""
Architecture du Réseau de Neurones Convolutif (CNN)
====================================================

Basé sur le code Keras fourni dans l'image
"""

from keras import layers
from keras import models
from keras.layers import Dropout, MaxPooling2D, Dense, Flatten, Conv2D

# Création du modèle séquentiel
model = models.Sequential()

# Couche 1: Convolution 2D
# - 64 filtres de taille (3, 3)
# - Fonction d'activation: ReLU
# - Forme d'entrée: (227, 227, 3) - images RGB de 227x227 pixels
model.add(layers.Conv2D(64, (3, 3), activation='relu',
                        input_shape=(227, 227, 3)))

# Couche 2: Max Pooling
# - Taille de la fenêtre: (2, 2)
model.add(layers.MaxPooling2D((2, 2)))

# Couche 3: Convolution 2D
# - 128 filtres de taille (3, 3)
# - Fonction d'activation: ReLU
model.add(layers.Conv2D(128, (3, 3), activation='relu'))

# Couche 4: Max Pooling
# - Taille de la fenêtre: (2, 2)
model.add(layers.MaxPooling2D((2, 2)))

# Couche 5: Convolution 2D
# - 128 filtres de taille (3, 3)
# - Fonction d'activation: ReLU
model.add(layers.Conv2D(128, (3, 3), activation='relu'))

# Couche 6: Max Pooling
# - Taille de la fenêtre: (2, 2)
model.add(layers.MaxPooling2D((2, 2)))

# Couche 7: Flatten
# - Aplatit les données 3D en vecteur 1D
model.add(layers.Flatten())

# Couche 8: Dense (Fully Connected)
# - 256 neurones
# - Fonction d'activation: Sigmoid
model.add(layers.Dense(256, activation='sigmoid'))

# Couche 9: Dense (Couche de sortie)
# - 1 neurone
# - Fonction d'activation: Sigmoid (classification binaire)
model.add(layers.Dense(1, activation='sigmoid'))


# Affichage du résumé de l'architecture
print("\n" + "="*60)
print("ARCHITECTURE DU CNN")
print("="*60)
model.summary()

print("\n" + "="*60)
print("DESCRIPTION DES COUCHES")
print("="*60)
print("""
INPUT: Images RGB (227x227x3)
    ↓
CONV2D (64 filtres 3x3) + ReLU
    ↓
MAX POOLING (2x2)
    ↓
CONV2D (128 filtres 3x3) + ReLU
    ↓
MAX POOLING (2x2)
    ↓
CONV2D (128 filtres 3x3) + ReLU
    ↓
MAX POOLING (2x2)
    ↓
FLATTEN
    ↓
DENSE (256 neurones) + Sigmoid
    ↓
DENSE (1 neurone) + Sigmoid
    ↓
OUTPUT: Classification binaire (0 ou 1)
""")

print("\n" + "="*60)
print("CARACTÉRISTIQUES")
print("="*60)
print(f"Nombre total de couches: {len(model.layers)}")
print(f"Nombre de paramètres: {model.count_params():,}")
print("\nType de problème: Classification binaire")
print("Fonction de perte recommandée: binary_crossentropy")
print("Métrique recommandée: accuracy")

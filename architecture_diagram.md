# Architecture du Réseau de Neurones Convolutif (CNN)

## Schéma de l'Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT LAYER                              │
│              Images RGB: 227 × 227 × 3                      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                 CONV2D LAYER 1                              │
│         64 filtres (3×3), activation='relu'                 │
│              Output: 225 × 225 × 64                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              MAX POOLING 2D LAYER 1                         │
│                  Pool size: (2×2)                           │
│              Output: 112 × 112 × 64                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                 CONV2D LAYER 2                              │
│        128 filtres (3×3), activation='relu'                 │
│              Output: 110 × 110 × 128                        │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              MAX POOLING 2D LAYER 2                         │
│                  Pool size: (2×2)                           │
│               Output: 55 × 55 × 128                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                 CONV2D LAYER 3                              │
│        128 filtres (3×3), activation='relu'                 │
│               Output: 53 × 53 × 128                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              MAX POOLING 2D LAYER 3                         │
│                  Pool size: (2×2)                           │
│               Output: 26 × 26 × 128                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   FLATTEN LAYER                             │
│          Conversion 3D → 1D: 86,528 neurones                │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  DENSE LAYER 1                              │
│         256 neurones, activation='sigmoid'                  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  DENSE LAYER 2 (OUTPUT)                     │
│          1 neurone, activation='sigmoid'                    │
│              Classification binaire (0 ou 1)                │
└─────────────────────────────────────────────────────────────┘
```

## Détails des Couches

### Partie Convolutive (Feature Extraction)

| Couche | Type | Paramètres | Output Shape |
|--------|------|------------|--------------|
| 1 | Conv2D | 64 filtres (3×3), ReLU | (225, 225, 64) |
| 2 | MaxPooling2D | Pool (2×2) | (112, 112, 64) |
| 3 | Conv2D | 128 filtres (3×3), ReLU | (110, 110, 128) |
| 4 | MaxPooling2D | Pool (2×2) | (55, 55, 128) |
| 5 | Conv2D | 128 filtres (3×3), ReLU | (53, 53, 128) |
| 6 | MaxPooling2D | Pool (2×2) | (26, 26, 128) |

### Partie Classification (Fully Connected)

| Couche | Type | Paramètres | Output Shape |
|--------|------|------------|--------------|
| 7 | Flatten | - | (86528,) |
| 8 | Dense | 256 neurones, Sigmoid | (256,) |
| 9 | Dense | 1 neurone, Sigmoid | (1,) |

## Caractéristiques du Modèle

- **Type**: Réseau de Neurones Convolutif (CNN)
- **Tâche**: Classification binaire
- **Input**: Images RGB de 227×227 pixels
- **Output**: Probabilité entre 0 et 1
- **Nombre de couches**: 9
- **Fonctions d'activation**: 
  - ReLU pour les couches convolutives
  - Sigmoid pour les couches denses

## Utilisation Recommandée

```python
# Compilation du modèle
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Entraînement
model.fit(
    train_data,
    train_labels,
    epochs=20,
    batch_size=32,
    validation_data=(val_data, val_labels)
)
```

## Applications Possibles

Ce type d'architecture est adapté pour:
- Classification d'images (ex: chat vs chien, voiture vs moto)
- Détection de présence/absence d'objets
- Classification binaire de scènes

# Suppression Intelligente d'Objets : Segmentation et Inpainting

Ce projet académique de Computer Vision consiste à développer une application permettant de supprimer un objet indésirable d'une photo de manière transparente en combinant des techniques de segmentation et de reconstruction d'images (inpainting).

---

## Démarrer l'application

Avec Docker (le premier lancement est long, car il télécharge les modèles) :

```bash
bash run_app.sh               # http://localhost:7860
bash run_app.sh --port 7861   # si le port 7860 est déjà utilisé
```

Pour développer, sans Docker (Python 3.11, [uv](https://docs.astral.sh/uv/) et Node.js 22) :

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install --torch-backend=cpu -r backend/requirements-dev.txt -r ml/requirements.txt
uvicorn backend.app.main:app --port 7860    # API

cd frontend && npm ci && npm run dev        # interface, dans un autre terminal
```

Tests :

```bash
python -m pytest backend/tests ml/tests
cd frontend && npm run lint && npm run test && npm run build
```

Mise en ligne sur Azure : voir [docs/deployment.md](docs/deployment.md).

---

## Présentation du Projet

L'objectif est d'effacer des éléments non désirés sur des photos fixes en deux étapes principales :

1. **Segmentation :** Obtenir un masque binaire précis de l'objet sélectionné.
2. **Inpainting :** Reconstruire la zone masquée pour qu'elle s'intègre naturellement dans le décor.

Le projet s'appuie sur des modèles pré-entraînés pour privilégier la compréhension, l'intégration et l'évaluation rigoureuse des performances, sans passer par un entraînement lourd de modèles *from scratch*.

---

## Objectifs & Périmètre

### Inclus dans le projet :

- Photos fixes (un objet à la fois, sélection par clic ou par rectangle).
- Interface web simple, avec correction du masque au pinceau.
- Comparaison visuelle avant/après et téléchargement des résultats.
- Développement d'une API Backend pour orchestrer les modèles.
- Mise en place d'une pipeline CI/CD pour automatiser les tests et le déploiement.

### Exclus :

- Traitement vidéo.
- Entraînement de modèles *from scratch*.
- Gestion des comptes utilisateurs.

---

## Choix Techniques

- **Segmentation :** MobileSAM, à partir d'un clic ou d'un rectangle.
- **Inpainting :** LaMa ; OpenCV (Telea) prend le relais si LaMa ne peut pas fonctionner. Stable Diffusion a été testé, mais pas retenu.
- **Choix des modèles :** six combinaisons comparées, voir [docs/pipeline_selection.md](docs/pipeline_selection.md).
- **Langage & Bibliothèques :** Python, PyTorch, OpenCV.
- **Interface Web :** React, TypeScript et Vite.
- **Backend :** FastAPI.
- **Environnement d'expérimentation :** Google Colab ou Kaggle (GPU selon les ressources disponibles).
- **Conteneurisation :** Docker.
- **CI/CD :** GitHub Actions et Jenkins.
- **Déploiement :** Azure Container Apps.

---

## Architecture du Projet

Le projet adopte une architecture **monorepo**, organisée en trois composants principaux : `frontend/`, `backend/` et `ml/`.

Cette organisation permet de séparer l'interface utilisateur, la logique applicative et les modèles de Computer Vision, tout en facilitant les tests automatisés et l'intégration continue.

### Structure des dossiers

```text
retouche_image_intelligente/
│
├── frontend/                   # Interface utilisateur React
│   ├── src/
│   │   ├── components/editor/  # Éditeur : photo, sélection, pinceau, avant/après
│   │   └── utils/              # Coordonnées, masque, appels à l'API (avec tests)
│   └── public/                 # Ressources statiques
│
├── backend/                    # API FastAPI
│   ├── app/
│   │   ├── api/                # Endpoints REST
│   │   ├── services/           # Lecture des images, appel des modèles
│   │   ├── schemas/            # Validation des requêtes
│   │   └── main.py             # Point d'entrée de l'API
│   └── tests/                  # Tests Backend
│
├── ml/                         # Computer Vision et Deep Learning
│   ├── segmentation/
│   │   ├── training/           # Expérimentations / fine-tuning
│   │   ├── evaluation/         # Évaluation de SAM
│   │   └── inference/          # Génération des masques
│   │
│   ├── retouching/
│   │   ├── training/           # Expérimentations / fine-tuning
│   │   ├── evaluation/         # Évaluation de l'inpainting
│   │   └── inference/          # Reconstruction des images
│   │
│   ├── benchmark/              # Comparaison des modèles
│   ├── configs/                # Réglages du pipeline
│   ├── common/
│   │   ├── pipeline.py         # Segmentation + inpainting
│   │   ├── preprocessing/      # Prétraitement des images
│   │   └── postprocessing/     # Post-traitement des résultats
│   │
│   ├── notebooks/              # Expérimentations Kaggle / Colab
│   └── tests/                  # Tests Machine Learning
│
├── .github/
│   └── workflows/
│       ├── ci.yml              # Intégration continue
│       └── cd.yml              # Déploiement continu
│
├── docs/                       # Documentation technique
├── Dockerfile                  # Application complète, modèles inclus
├── run_app.sh                  # Construit et démarre l'application
├── .gitignore
└── README.md
```

### Description des composants

**Frontend — React & TypeScript**

Interface permettant à l'utilisateur d'importer une image, de sélectionner un objet par clic ou par rectangle, de corriger le masque (marge, pinceau), de comparer avant/après et de télécharger l'image modifiée en taille réelle.

**Backend — FastAPI**

API REST sans mémoire : le navigateur envoie la photo à chaque requête, et rien n'est enregistré.

| Route | Reçoit | Renvoie |
| --- | --- | --- |
| `GET /api/health` | | État du serveur |
| `POST /api/segment` | `file`, et `x`, `y` ou `x1`, `y1`, `x2`, `y2` (pixels de la photo d'origine) | JSON : `width`, `height`, `mask` (PNG en base64), `timings` |
| `POST /api/inpaint` | `file`, `mask` (PNG de même taille) | PNG en taille réelle |
| `POST /api/process` | `file` | La même image en PNG (ancienne route de test) |

Limites : JPEG ou PNG, 15 Mo, 25 mégapixels. Documentation interactive : `/docs`.

**Machine Learning — Computer Vision**

Regroupe les modèles pré-entraînés et les fonctions nécessaires à leur utilisation :

- **Segmentation :** MobileSAM pour générer le masque de l'objet sélectionné.
- **Inpainting :** LaMa pour reconstruire la zone masquée.
- **Secours :** OpenCV Telea, si LaMa ne peut pas fonctionner.

**CI/CD — GitHub Actions & Jenkins**

- **GitHub Actions CI :** validation automatique des Pull Requests,
  tests backend avec Pytest, analyse ESLint et build React.
- **Jenkins CI :** pipeline déclaratif composé des stages Checkout,
  Build et Test, avec déclenchement automatique via Poll SCM.
- **GitHub Actions CD :** construction de l'image Docker,
  publication sur GHCR et déploiement manuel sur Azure Container Apps.

### Pipeline de traitement

```text
Photo + clic ou rectangle
    │
    ▼
POST /api/segment (MobileSAM)
    │
    │ Masque de l'objet
    ▼
Correction dans le navigateur (marge, pinceau)
    │
    │ Photo + masque corrigé
    ▼
POST /api/inpaint (LaMa)
    │
    │ Image reconstruite
    ▼
Comparaison avant/après
et téléchargement
```

Les modèles ont été évalués sur Kaggle (GPU). L'application fonctionne sur CPU.

---

## Équipe du Projet

**Membres de l'équipe :**

- MADIH Mohamed Nizar
- AZEROUAL Abderrahim
- KOULA Amine
- HARTI Ilyas
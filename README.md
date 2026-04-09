# FinanceBot — Analyse de rapports annuels avec IA

> Un assistant personnel qui lit tes rapports annuels en PDF et répond à des questions précises sur les risques, les chiffres clés et les tendances — propulsé par LangChain, OpenRouter et LangSmith.

---

## C'est quoi ce projet ?

FinanceBot est un chatbot qui permet d'**interroger des rapports annuels d'entreprises en langage naturel**. Au lieu de lire 200 pages d'un rapport, tu poses une question comme :

> *"Quels sont les risques réglementaires mentionnés dans ce rapport ?"*

Et le bot te répond en se basant uniquement sur le contenu du document, sans rien inventer.

Le projet utilise une technique appelée **RAG (Retrieval-Augmented Generation)** :
1. Les PDFs sont découpés en petits morceaux et stockés dans une base de données
2. Quand tu poses une question, les morceaux les plus pertinents sont récupérés
3. Un modèle de langage (LLM) génère une réponse à partir de ces morceaux

---

## Prérequis

Avant de commencer, assure-toi d'avoir installé :

- **Python 3.10, 3.11 ou 3.12** (⚠️ Python 3.14 n'est pas encore compatible avec certaines librairies)
- **pip** (gestionnaire de paquets Python, inclus avec Python)
- Un éditeur de code (VS Code recommandé)

Tu auras aussi besoin de deux comptes gratuits :

| Service | Rôle | Lien |
|---|---|---|
| OpenRouter | Accéder aux modèles LLM (GPT-4, Mistral, etc.) | https://openrouter.ai |
| LangSmith | Observer et évaluer les réponses du bot | https://smith.langchain.com |

---

## Structure du projet

```
financebot/
├── data/              ← Place tes fichiers PDF ici
├── vectorstore/       ← Base de données vectorielle (créée automatiquement)
├── .env               ← Tes clés API (ne jamais partager ce fichier !)
├── ingest.py          ← Script pour charger les PDFs dans la base
├── chat.py            ← Script pour lancer le chatbot
└── requirements.txt   ← Liste des dépendances Python
```

---

## Installation — étape par étape

### Étape 1 — Clone ou télécharge le projet

Télécharge le dossier du projet et ouvre un terminal dedans.

### Étape 2 — Installe les dépendances

```bash
pip install -r requirements.txt
```

Si tu rencontres une erreur sur `langchain.text_splitter`, installe aussi :

```bash
pip install langchain-text-splitters langchain-core
```

### Étape 3 — Configure tes clés API

Crée un fichier `.env` à la racine du projet et remplis-le comme ceci :

```env
# Clé OpenRouter (obtenue sur https://openrouter.ai/keys)
OPENAI_API_KEY=sk-or-xxxxxxxxxxxxxxxx
OPENAI_API_BASE=https://openrouter.ai/api/v1

# Clé LangSmith (obtenue sur https://smith.langchain.com → Settings → API Keys)
# Choisis "Personal Access Token" lors de la création
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=ls__xxxxxxxxxxxxxxxx
LANGCHAIN_PROJECT=financebot
```

> ⚠️ Ne partage jamais ce fichier `.env`. Il contient tes clés personnelles.

### Étape 4 — Ajoute tes PDFs

Copie un ou plusieurs rapports annuels au format PDF dans le dossier `data/`.

### Étape 5 — Lance l'ingestion

Cette étape lit tes PDFs, les découpe et les stocke dans la base de données. À faire **une seule fois** (ou à chaque fois que tu ajoutes de nouveaux PDFs).

```bash
python ingest.py
```

Tu dois voir quelque chose comme :

```
=== FinanceBot — Ingestion des PDFs ===

Chargement : rapport_annuel_2023.pdf
  → 187 pages chargées

Total : 742 chunks créés depuis 187 pages

Création des embeddings et stockage dans ChromaDB...
Base vectorielle sauvegardée dans 'vectorstore/'

Ingestion terminée !
```

### Étape 6 — Lance le chatbot

```bash
python chat.py
```

Tu peux maintenant poser des questions !

```
=== FinanceBot — Analyse de rapports annuels ===
Tape 'quit' pour quitter.

Ta question : Quels sont les risques mentionnés dans le rapport ?

Recherche en cours...

Réponse :
Le rapport annuel identifie plusieurs catégories de risques...
```

---

## Exemples de questions à poser

### Risques
- *Quels sont les principaux risques mentionnés dans le rapport ?*
- *Y a-t-il des risques réglementaires ou juridiques identifiés ?*
- *L'entreprise mentionne-t-elle des risques liés aux marchés financiers ?*

### Performance financière
- *Quel est le chiffre d'affaires total de l'entreprise ?*
- *Quelle est la marge nette sur la période ?*
- *Quel est le niveau d'endettement de l'entreprise ?*

### Stratégie
- *Quelles sont les priorités stratégiques annoncées ?*
- *L'entreprise mentionne-t-elle des projets d'acquisition ?*

### Synthèse
- *Fais un résumé exécutif du rapport en 5 points clés*
- *Si tu devais identifier les 3 signaux d'alerte, lesquels seraient-ils ?*

---

## Observer les réponses avec LangSmith

LangSmith est branché automatiquement dès que le fichier `.env` est bien configuré. Il enregistre chaque question posée et te permet de voir :

- **Quels passages du PDF ont été utilisés** pour construire la réponse
- **Le prompt exact** envoyé au modèle
- **La latence et le nombre de tokens** consommés
- **Les éventuelles erreurs** dans la chaîne

Pour y accéder, va sur [smith.langchain.com](https://smith.langchain.com) et clique sur le projet **financebot** dans le menu de gauche.

---

## Résolution des erreurs courantes

| Erreur | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'langchain.text_splitter'` | `pip install langchain-text-splitters` |
| `ModuleNotFoundError: No module named 'langchain.prompts'` | `pip install langchain-core` |
| `Aucun PDF trouvé dans le dossier 'data/'` | Vérifie que tes fichiers sont bien dans le dossier `data/` et qu'ils ont l'extension `.pdf` |
| Warning Pydantic V1 / Python 3.14 | Non bloquant, mais il est conseillé d'utiliser Python 3.11 pour éviter des incompatibilités |
| Erreur d'authentification OpenRouter | Vérifie que ta clé `OPENAI_API_KEY` dans `.env` commence bien par `sk-or-` |

---

## Stack technique

| Composant | Rôle |
|---|---|
| **LangChain** | Orchestration de la chaîne RAG |
| **LangSmith** | Traçabilité, évaluation et monitoring |
| **OpenRouter** | Accès aux modèles LLM (gpt-4o-mini par défaut) |
| **ChromaDB** | Base de données vectorielle locale |
| **PyMuPDF** | Lecture et extraction de texte des PDFs |
| **Python-dotenv** | Gestion des variables d'environnement |

---

## Contribuer

Si tu veux ajouter des PDFs ou modifier le comportement du bot, les deux fichiers principaux à modifier sont :

- `ingest.py` — pour changer la taille des chunks ou le modèle d'embedding
- `chat.py` — pour modifier le prompt ou le modèle LLM utilisé

N'hésite pas à poser des questions à l'équipe si tu bloques sur une étape !

---

*Projet réalisé dans le cadre de la MasterClass LangSmith — Usage personnel, Finance / Rapports annuels*
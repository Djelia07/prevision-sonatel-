# Tableau de bord Streamlit : prévision de l’action Sonatel (BRVM)

Mémoire de Master 2 Data Science et IA (ISI) – Djelia Ndiaye.

Cette application est le **module 6 (Présentation, fonctionnalité F5)** du système data science. Elle lit les résultats produits par le notebook Colab et recalcule, à chaque ouverture, la prévision de la prochaine séance.

## Contenu du dossier

```
sonatel_app/
├── app.py              ← l’application
├── requirements.txt    ← les bibliothèques à installer
└── donnees/            ← les résultats du notebook (série corrigée, prévisions, tableaux)
```

## Les cinq pages

| Page | Pour qui | Ce qu’elle montre |
|---|---|---|
| Accueil | tout le monde | le contexte (BRVM, Sonatel), le problème et le fonctionnement du système |
| Actionnaire | l’actionnaire (le décideur) | le cours prévu pour la prochaine séance, le sens, la fourchette à 90 % et la fiche à télécharger |
| Analyste de la BRVM | l’analyste de la BRVM | la série corrigée, les jours de dividende, les rendements et le journal des corrections |
| Analyste financier | l’analyste financier | les 8 modèles comparés, les erreurs par trimestre et par période calme ou agitée |
| Chercheur | le chercheur | la méthode, le test de Diebold-Mariano, les réponses à H1 et H2 et toutes les données |

## Lancer l’application sur son ordinateur

1. Installer Python (version 3.10 ou plus).
2. Ouvrir un terminal dans le dossier `sonatel_app`, puis taper :

```
pip install -r requirements.txt
streamlit run app.py
```

3. L’application s’ouvre dans le navigateur, à l’adresse http://localhost:8501.

## Lancer l’application dans Google Colab

1. Dans Colab, cliquer sur l’icône **dossier** à gauche et téléverser le fichier `sonatel_app.zip`.
2. Exécuter ces cellules :

```
!unzip -q sonatel_app.zip
%cd sonatel_app
!pip install -q -r requirements.txt
!curl -s ipv4.icanhazip.com          # affiche un mot de passe : le copier
!streamlit run app.py &>/content/logs.txt &
!npx -y localtunnel --port 8501
```

3. Cliquer sur le lien `https://….loca.lt` qui s’affiche, puis coller le mot de passe copié.

## Mettre l’application en ligne (gratuit)

1. Mettre le dossier `sonatel_app` sur GitHub.
2. Aller sur https://share.streamlit.io, se connecter avec GitHub, choisir le dépôt et le fichier `app.py`.
3. L’application reçoit une adresse publique, que l’on peut donner au jury.

## Mettre à jour les données

Après une nouvelle exécution du notebook, deux possibilités :

- remplacer les fichiers du dossier `donnees/` par les nouveaux fichiers produits ;
- ou, dans l’application, ouvrir « Mettre à jour les données » (barre de gauche) et téléverser `services/analyste_brvm_serie_corrigee.csv` : la prévision de la prochaine séance est alors recalculée avec la nouvelle série.

## À savoir

- Le modèle publié est XGBoost (M2), le modèle seul qui s’est le moins trompé sur le test, hors naïf. Il se ré-entraîne en quelques secondes sur toutes les séances.
- Sur le test, aucun modèle ne bat nettement le modèle naïf. L’application donne surtout une marge d’erreur réaliste.
- Cette application n’est pas un conseil d’achat ou de vente.

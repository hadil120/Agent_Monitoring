# Agent_Monitoring

Agent « Goal Setting & Monitoring » : un LLM écrit du code, de vrais tests le vérifient, un second rôle LLM le relit, et l'agent recommence jusqu'à atteindre les objectifs (ou la limite d'itérations).

## Fonctionnement

Boucle : **Define → Plan → Act → Monitor → Adapt**

| Rôle | Description |
|---|---|
| Programmer (LLM) | Écrit puis corrige le code |
| Tests | Exécutés dans un sous-processus (mesure objective) |
| Reviewer (LLM) | Critique le code et juge si les objectifs sont atteints (True / False) |

Un run se termine avec succès quand tous les tests passent **et** que le juge répond True. Maximum 5 itérations par run.

**Cas d'usage :** écrire une fonction Python `binary_gap(n)` qui retourne la plus longue suite de zéros entourée de uns dans l'écriture binaire d'un entier positif.

## Installation

```bash
pip install -r requirements.txt
pip install langchain-groq
```

## Utilisation

Mode simulation (sans clé API) :

```bash
python goal_agent.py --simulate --runs 20
```

Avec un LLM via Groq, après avoir créé une clé sur https://console.groq.com/keys :

```powershell
# Windows PowerShell
$env:GROQ_API_KEY="votre_cle"
python goal_agent.py --provider groq --runs 3
```

```bash
# Mac / Linux
export GROQ_API_KEY="votre_cle"
python goal_agent.py --provider groq --runs 3
```

## Fichiers générés

- `kpi_runs.json` : détail des runs et des itérations
- `dashboard.html` : tableau de bord, à ouvrir dans un navigateur

## Indicateurs (KPI)

| KPI | Signification |
|---|---|
| Goal attainment | % de runs qui atteignent tous les objectifs avant la limite |
| Iterations to success | Nombre moyen d'itérations des runs réussis |
| Test pass rate | % de tests réussis, toutes itérations confondues |
| Judge-test agreement | % d'itérations où le verdict du juge concorde avec les tests |

## Résultats obtenus

Groq, 3 runs, 5 itérations au total :

| KPI | Valeur |
|---|---|
| Goal attainment | 100 % |
| Iterations to success | 1,67 |
| Test pass rate | 99,1 % |
| Judge-test agreement | 80 % |

L'échantillon est petit : ces chiffres illustrent le fonctionnement de l'agent, ils ne permettent pas de conclure sur la fiabilité du modèle.

## Précautions

- Ne jamais écrire la clé API dans le code ni la publier.
- Le code généré par le LLM est exécuté sur la machine : le sous-processus n'est pas un bac à sable sécurisé.

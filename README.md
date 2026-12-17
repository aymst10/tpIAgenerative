# TP IA générative

Le dépôt est rangé par activité. Chaque partie contient un notebook et les fichiers Python qu'il appelle.

## Activité 1 — Mise en œuvre de PyTorch

- `activite_01_pytorch/partie_1_demo/` : tenseurs, autograd, module et boucle d'apprentissage.
- `activite_01_pytorch/partie_2_exercices/exercice_1_regression/` : salaire selon l'ancienneté et l'expertise.
- `activite_01_pytorch/partie_2_exercices/exercice_2_iris/` : classification Iris.
- `activite_01_pytorch/partie_2_exercices/exercice_3_mlp_mnist/` : MLP sur MNIST.
- `activite_01_pytorch/partie_2_exercices/exercice_4_cnn_mnist/` : CNN sur MNIST.

## Activité 2 — Modèles génératifs

- `activite_02_modeles_generatifs/partie_1/` : MNIST, classifieur, auto-encodeur et VAE.

## Activité 3 — RAG multimodal agentique

Le code est dans `activite_03_rag_multimodal/code/`. Chaque étape a son notebook.

- `etape_1_extraction` : texte et images du PDF.
- `etape_2_vectorisation` : CLIP ViT-B-32, vecteurs normalisés.
- `etape_3_indexation` : ChromaDB et identifiant SHA-256.
- `etape_4_recherche` : similarité cosinus, requête texte ou image.
- `etape_5_outil` : `retriever_tool`.
- `etape_6_agent` : graphe ReAct LangGraph.
- `etape_7_tests` : questions sur l'article.

## Activité 4 — Architecture Transformer

- `activite_04_architecture_transformer/partie_1_series_et_modeles/` : sinus, RNN, LSTM, Transformer, GPT-2 et BERT.
- `activite_04_architecture_transformer/partie_2_exercices/exercice_1_consommation/` : puissance électrique horaire.
- `activite_04_architecture_transformer/partie_2_exercices/exercice_2_mini_gpt/` : mini GPT par caractères.
- `activite_04_architecture_transformer/partie_2_exercices/exercice_3_mini_bert/` : mini BERT masqué.

## Activité 5 — Agents, LangGraph, MCP et SAV

Les clés d'API se mettent dans `.env`, à partir de `.env.example`. Elles ne sont pas écrites dans les notebooks.

- `activite_05_ia_agentique/partie_1_langchain/` : agent, mémoire, outils, garde-fous et RAG.
- `activite_05_ia_agentique/partie_2_langgraph/` : graphes, RAG agentique, Studio et Streamlit.
- `activite_05_ia_agentique/partie_3_mcp/` : serveur MCP sur le port 24000 et agent client.
- `activite_05_ia_agentique/partie_4_synthese_sav/` : orchestrateur documentation ou garantie.

## Activité 6 — Fine-tuning LoRA

- `activite_06_finetuning_classification/etape_1_evaluation/` : Qwen2.5-1.5B-Instruct évalué sur `validation.jsonl`.
- `activite_06_finetuning_classification/etape_2_finetuning/` : adaptateur LoRA, rechargement, comparaison, puis fusion.
- `activite_06_finetuning_classification/donnees/` : `train.jsonl` et `validation.jsonl`.

Les données MNIST sont dans `data/MNIST`. Ouvrez le notebook d'une partie puis exécutez ses cellules. Le dossier du notebook doit être le répertoire de travail, pour que `from regression import ...` trouve le fichier Python voisin.

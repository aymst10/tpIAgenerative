"""Fine-tuning SFT LoRA, rechargement de l'adaptateur et fusion."""

from __future__ import annotations

import gc
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from trl import SFTConfig, SFTTrainer

from chemins import ADAPTATEUR, BASE, CHECKPOINTS, FUSIONNE, TRAIN, VALIDATION, device
from evaluation import charger_base


def vers_prompt_completion(exemple: dict) -> dict:
    """La loss ne porte que sur la réponse JSON, pas sur la consigne ni la question."""
    messages = exemple["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def charger_jeux():
    data = load_dataset(
        "json",
        data_files={"train": str(TRAIN), "validation": str(VALIDATION)},
    )
    return data.map(vers_prompt_completion, remove_columns=["messages"])


def config_lora() -> LoraConfig:
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )


def config_entrainement() -> SFTConfig:
    return SFTConfig(
        output_dir=str(CHECKPOINTS),
        num_train_epochs=5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=(device == "cuda" and torch.cuda.is_bf16_supported()),
        max_length=512,
        completion_only_loss=True,
        seed=42,
        report_to="none",
    )


def creer_entraineur(modele, tokenizer, jeux):
    entraineur = SFTTrainer(
        model=modele,
        args=config_entrainement(),
        train_dataset=jeux["train"],
        eval_dataset=jeux["validation"],
        processing_class=tokenizer,
        peft_config=config_lora(),
    )
    entraineur.model.print_trainable_parameters()
    return entraineur


def entrainer(epochs: int | None = None):
    """Entraîne l'adaptateur et l'enregistre. `epochs` permet un essai court."""
    tokenizer, modele = charger_base()
    jeux = charger_jeux()
    arguments = config_entrainement()
    if epochs is not None:
        arguments.num_train_epochs = epochs
    entraineur = SFTTrainer(
        model=modele,
        args=arguments,
        train_dataset=jeux["train"],
        eval_dataset=jeux["validation"],
        processing_class=tokenizer,
        peft_config=config_lora(),
    )
    entraineur.model.print_trainable_parameters()
    entraineur.train()
    sauvegarder(entraineur, tokenizer)
    return entraineur, tokenizer


def sauvegarder(entraineur, tokenizer) -> None:
    ADAPTATEUR.mkdir(parents=True, exist_ok=True)
    entraineur.save_model(str(ADAPTATEUR))
    tokenizer.save_pretrained(ADAPTATEUR)
    print(f"Adaptateur sauvegardé dans {ADAPTATEUR}")
    for nom in sorted(os.listdir(ADAPTATEUR)):
        taille = os.path.getsize(ADAPTATEUR / nom) / 1e6
        print(f"  {nom:<35}{taille:9.2f} Mo")


def liberer(*objets) -> None:
    for objet in objets:
        del objet
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def recharger():
    """Repart du modèle de base identique, puis greffe l'adaptateur sauvegardé."""
    tokenizer, base = charger_base(BASE)
    modele = PeftModel.from_pretrained(base, str(ADAPTATEUR))
    modele.eval()
    return tokenizer, modele


def fusionner(modele, tokenizer):
    """W' = W + (alpha / r) * B A. Le résultat se charge sans PEFT."""
    fusionne = modele.merge_and_unload()
    FUSIONNE.mkdir(parents=True, exist_ok=True)
    fusionne.save_pretrained(FUSIONNE)
    tokenizer.save_pretrained(FUSIONNE)
    print(f"Modèle fusionné sauvegardé dans {FUSIONNE}")
    return fusionne

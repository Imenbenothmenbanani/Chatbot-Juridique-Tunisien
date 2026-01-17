"""
Script d'augmentation de données pour les datasets juridiques tunisiens
Utilise Ollama/Llama pour générer des variations des données existantes
"""

import json
import ollama
import time
import os
import sys
from typing import List, Dict
from datetime import datetime
import random

class DataAugmenter:
    """Classe pour augmenter les datasets juridiques"""
    
    def __init__(self, llm_model: str = "llama3.2:latest"):
        """Initialise l'augmenteur de données"""
        self.llm_model = llm_model
        self._check_ollama()
    
    def _check_ollama(self):
        """Vérifie qu'Ollama est disponible"""
        print("🔍 Vérification d'Ollama...")
        try:
            ollama.list()
            print("✅ Ollama est disponible")
        except Exception as e:
            print(f"❌ Erreur: Ollama n'est pas accessible: {str(e)}")
            sys.exit(1)
    
    def _generate_with_llm(self, prompt: str, max_retries: int = 3) -> str:
        """Génère du texte avec le LLM"""
        for attempt in range(max_retries):
            try:
                response = ollama.generate(
                    model=self.llm_model,
                    prompt=prompt,
                    options={
                        'temperature': 0.7,
                        'top_p': 0.9,
                        'num_predict': 200
                    }
                )
                return response['response'].strip()
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"⚠️  Erreur après {max_retries} tentatives: {str(e)}")
                    return ""
                time.sleep(1)
        return ""
    
    def paraphrase_description(self, description: str) -> str:
        """Paraphrase une description d'infraction"""
        prompt = f"""Paraphrase cette description d'infraction juridique en gardant le même sens juridique exact. 
Réponds UNIQUEMENT avec la paraphrase, sans explication ni commentaire.

Description originale: {description}

Paraphrase:"""
        
        paraphrased = self._generate_with_llm(prompt)
        return paraphrased if paraphrased else description
    
    def generate_example_variations(self, examples: List[str], num_variations: int = 2) -> List[str]:
        """Génère des variations d'exemples"""
        if not examples:
            return []
        
        new_examples = list(examples)  # Garder les originaux
        
        for example in examples[:min(2, len(examples))]:  # Prendre max 2 exemples originaux
            prompt = f"""Génère {num_variations} nouveaux exemples concrets d'infraction similaires à celui-ci, 
mais avec des situations différentes. Réponds UNIQUEMENT avec les exemples, un par ligne, sans numérotation.

Exemple de référence: {example}

Nouveaux exemples:"""
            
            variations_text = self._generate_with_llm(prompt)
            if variations_text:
                # Séparer les lignes et nettoyer
                variations = [v.strip() for v in variations_text.split('\n') if v.strip()]
                new_examples.extend(variations[:num_variations])
        
        return new_examples[:len(examples) + num_variations * 2]  # Limiter le nombre
    
    def generate_keyword_synonyms(self, keywords: List[str]) -> List[str]:
        """Génère des synonymes et mots-clés supplémentaires"""
        if not keywords:
            return []
        
        new_keywords = list(keywords)  # Garder les originaux
        
        # Prendre quelques mots-clés pour générer des synonymes
        selected_keywords = keywords[:min(3, len(keywords))]
        
        prompt = f"""Pour ces mots-clés juridiques, génère 3-5 synonymes ou termes associés en français.
Réponds UNIQUEMENT avec les mots, séparés par des virgules, sans explication.

Mots-clés: {', '.join(selected_keywords)}

Synonymes et termes associés:"""
        
        synonyms_text = self._generate_with_llm(prompt)
        if synonyms_text:
            # Extraire les mots séparés par virgules
            synonyms = [s.strip() for s in synonyms_text.replace('\n', ',').split(',') if s.strip()]
            new_keywords.extend(synonyms)
        
        # Dédupliquer tout en gardant l'ordre
        seen = set()
        unique_keywords = []
        for kw in new_keywords:
            kw_lower = kw.lower()
            if kw_lower not in seen:
                seen.add(kw_lower)
                unique_keywords.append(kw)
        return unique_keywords
    
    def augment_infraction(self, infraction: Dict, augmentation_factor: int = 2) -> List[Dict]:
        """Augmente une infraction en créant des variations"""
        augmented = []
        
        # Version originale
        augmented.append(infraction.copy())
        
        # Créer des variations
        for i in range(augmentation_factor):
            new_infraction = infraction.copy()
            
            # Paraphrase de la description
            if i == 0:  # Paraphrase seulement pour la première variation
                new_description = self.paraphrase_description(infraction['description'])
                if new_description and new_description != infraction['description']:
                    new_infraction['description'] = new_description
            
            # Générer des variations d'exemples
            if infraction.get('exemples'):
                new_examples = self.generate_example_variations(
                    infraction['exemples'], 
                    num_variations=1
                )
                if new_examples:
                    new_infraction['exemples'] = new_examples
            
            # Générer des synonymes de mots-clés
            if infraction.get('mots_cles'):
                new_keywords = self.generate_keyword_synonyms(infraction['mots_cles'])
                if new_keywords:
                    new_infraction['mots_cles'] = new_keywords
            
            # Nouvel ID unique pour la variation
            new_infraction['id'] = f"{infraction['id']}_aug_{i+1}"
            
            augmented.append(new_infraction)
            
            # Petite pause pour éviter la surcharge
            time.sleep(0.5)
        
        return augmented
    
    def augment_dataset(self, input_file: str, output_file: str = None, augmentation_factor: int = 2):
        """Augmente un dataset complet"""
        print("\n" + "="*70)
        print("🚀 AUGMENTATION DE DONNÉES")
        print("="*70)
        
        # Charger le dataset
        print(f"\n📚 Chargement du dataset: {input_file}")
        if not os.path.exists(input_file):
            print(f"❌ Fichier non trouvé: {input_file}")
            return False
        
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        infractions = data['infractions']
        print(f"✅ {len(infractions)} infractions chargées")
        
        # Créer backup AVANT modification
        backup_file = input_file.replace('.json', f'_backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
        print(f"\n💾 Création d'un backup de sécurité: {backup_file}")
        print(f"   Le fichier original sera mis à jour avec les données augmentées")
        with open(backup_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        # Augmenter chaque infraction
        augmented_infractions = []
        total = len(infractions)
        
        print(f"\n🔄 Augmentation en cours (facteur: {augmentation_factor})...")
        print("⏳ Cela peut prendre plusieurs minutes...\n")
        
        for i, infraction in enumerate(infractions):
            print(f"   [{i+1}/{total}] Traitement: {infraction['infraction'][:50]}...", end='\r')
            
            try:
                variations = self.augment_infraction(infraction, augmentation_factor)
                augmented_infractions.extend(variations)
            except Exception as e:
                print(f"\n⚠️  Erreur sur infraction {infraction.get('id', i+1)}: {str(e)}")
                # Ajouter l'original en cas d'erreur
                augmented_infractions.append(infraction.copy())
        
        print(f"\n\n✅ {len(augmented_infractions)} infractions générées (original: {len(infractions)})")
        print(f"   Augmentation: {len(augmented_infractions) / len(infractions):.1f}x")
        
        # Mettre à jour les IDs séquentiels
        for idx, infraction in enumerate(augmented_infractions):
            if '_aug_' in str(infraction['id']):
                # Garder l'ID augmenté pour traçabilité
                pass
            else:
                # ID original reste tel quel
                pass
        
        # Préparer le nouveau dataset
        augmented_data = data.copy()
        augmented_data['infractions'] = augmented_infractions
        augmented_data['dataset_info']['version'] = data['dataset_info'].get('version', '1.0') + '_augmented'
        augmented_data['dataset_info']['date_augmentation'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        augmented_data['dataset_info']['augmentation_factor'] = augmentation_factor
        augmented_data['dataset_info']['original_count'] = len(infractions)
        augmented_data['dataset_info']['augmented_count'] = len(augmented_infractions)
        
        # Déterminer le fichier de sortie
        # Par défaut, sauvegarder dans le même fichier (backup déjà créé)
        if output_file is None:
            output_file = input_file  # Sauvegarder dans le fichier original (backup déjà fait)
        
        # Sauvegarder dans le fichier original (backup déjà créé)
        print(f"\n💾 Mise à jour du fichier: {output_file}")
        if output_file == input_file:
            print(f"   ⚠️  Le fichier original sera remplacé (backup: {backup_file})")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(augmented_data, f, ensure_ascii=False, indent=2)
        
        print("\n" + "="*70)
        print("✅ AUGMENTATION TERMINÉE")
        print("="*70)
        print(f"\n📊 Statistiques:")
        print(f"   Original: {len(infractions)} infractions")
        print(f"   Augmenté: {len(augmented_infractions)} infractions")
        print(f"   Facteur: {len(augmented_infractions) / len(infractions):.2f}x")
        print(f"\n📁 Fichiers:")
        print(f"   Backup: {backup_file}")
        print(f"   Dataset mis à jour: {output_file}")
        print("="*70 + "\n")
        
        return True


def main():
    """Fonction principale"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Augmente les datasets juridiques tunisiens')
    parser.add_argument('--input', '-i', type=str, required=True,
                       help='Fichier dataset d\'entrée (JSON)')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Fichier dataset de sortie (par défaut: input_augmented.json)')
    parser.add_argument('--factor', '-f', type=int, default=2,
                       help='Facteur d\'augmentation (nombre de variations par infraction, défaut: 2)')
    parser.add_argument('--model', '-m', type=str, default='llama3.2:latest',
                       help='Modèle Ollama à utiliser (défaut: llama3.2:latest)')
    
    args = parser.parse_args()
    
    # Créer l'augmenteur
    augmenter = DataAugmenter(llm_model=args.model)
    
    # Augmenter le dataset
    success = augmenter.augment_dataset(
        input_file=args.input,
        output_file=args.output,
        augmentation_factor=args.factor
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    # Si appelé sans arguments, utiliser les datasets par défaut
    if len(sys.argv) == 1:
        print("\n" + "="*70)
        print("🚀 AUGMENTATION DES DATASETS PAR DÉFAUT")
        print("="*70)
        
        datasets = [
            "dataset_sanctions_tunisie.json",
            "dataset_juridique_tunisien.json"
        ]
        
        augmenter = DataAugmenter()
        
        for dataset in datasets:
            if os.path.exists(dataset):
                print(f"\n{'='*70}")
                print(f"📚 Traitement de: {dataset}")
                print(f"{'='*70}")
                augmenter.augment_dataset(dataset, augmentation_factor=2)
            else:
                print(f"\n⚠️  Fichier non trouvé: {dataset}")
        
        print("\n✅ Traitement terminé!")
    else:
        exit(main())
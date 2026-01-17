"""
Script simplifié pour lancer l'augmentation des datasets
Utilisation: python run_augmentation.py

IMPORTANT:
- ✅ AUGMENTATION INTELLIGENTE avec Ollama/Llama 3.2 (pas de duplication)
- 📚 Traite TOUS les datasets disponibles (pas un seul)
- 📈 Nombre de lignes ajoutées = facteur d'augmentation × nombre d'infractions
  Exemple: 67 infractions × facteur 2 = ~201 infractions totales (67 originales + 134 augmentées)
"""

import os
import sys
import io
from data_augmentation import DataAugmenter

# Configurer l'encodage UTF-8 pour Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def main():
    """Lance l'augmentation sur les deux datasets"""
    print("\n" + "="*70)
    print("🚀 AUGMENTATION DES DATASETS JURIDIQUES TUNISIENS")
    print("="*70)
    
    datasets = [
        "dataset_sanctions_tunisie.json",
        
    ]
    
    # Vérifier quels fichiers existent
    available_datasets = [d for d in datasets if os.path.exists(d)]
    
    if not available_datasets:
        print("\n❌ Aucun dataset trouvé!")
        print("   Fichiers recherchés:")
        for d in datasets:
            print(f"   - {d}")
        return 1
    
    print(f"\n📚 Datasets trouvés: {len(available_datasets)}")
    for d in available_datasets:
        print(f"   ✓ {d}")
    
    # Calculer le nombre approximatif d'infractions
    total_infractions = 0
    for dataset in available_datasets:
        try:
            import json
            with open(dataset, 'r', encoding='utf-8') as f:
                data = json.load(f)
                count = len(data.get('infractions', []))
                total_infractions += count
        except:
            pass
    
    # Demander confirmation
    print("\n" + "="*70)
    print("ℹ️  INFORMATIONS IMPORTANTES")
    print("="*70)
    print("\n✅ AUGMENTATION INTELLIGENTE:")
    print("   - Utilise Ollama/Llama 3.2 pour générer du contenu intelligent")
    print("   - Paraphrase les descriptions (même sens, formulation différente)")
    print("   - Génère de nouveaux exemples concrets")
    print("   - Ajoute des synonymes et termes associés")
    print("   - PAS de duplication simple!")
    
    print(f"\n📊 DATASETS À TRAITER: {len(available_datasets)}")
    print("   Le script va traiter TOUS les datasets trouvés (pas un seul)")
    
    if total_infractions > 0:
        print(f"\n📈 ESTIMATION:")
        print(f"   - Infractions totales: ~{total_infractions}")
        print(f"   - Avec facteur 2: ~{total_infractions * 3} infractions au total")
        print(f"   - Lignes ajoutées: ~{total_infractions * 2} nouvelles infractions")
    
    print("\n⚠️  ATTENTION:")
    print("   - Des backups seront créés automatiquement")
    print("   - Le processus peut prendre 15-45 minutes selon la taille")
    print("   - Facteur d'augmentation par défaut: 2 (2 variations par infraction)")
    print("   - Chaque dataset sera traité séparément")
    
    response = input("\n👉 Continuer? (o/n): ").strip().lower()
    if response != 'o':
        print("\n❌ Annulé par l'utilisateur")
        return 0
    
    # Demander le facteur d'augmentation
    try:
        factor = input("\n👉 Facteur d'augmentation (1-3, défaut: 2): ").strip()
        factor = int(factor) if factor else 2
        if factor < 1 or factor > 3:
            print("⚠️  Facteur invalide, utilisation de 2 par défaut")
            factor = 2
    except ValueError:
        factor = 2
    
    # Créer l'augmenteur
    print("\n🔧 Initialisation...")
    augmenter = DataAugmenter()
    
    # Traiter chaque dataset (TOUS les datasets trouvés)
    results = []
    total_original = 0
    total_augmented = 0
    
    for idx, dataset in enumerate(available_datasets, 1):
        print(f"\n{'='*70}")
        print(f"📁 DATASET {idx}/{len(available_datasets)}: {dataset}")
        print(f"{'='*70}")
        
        try:
            # Compter les infractions avant
            import json
            with open(dataset, 'r', encoding='utf-8') as f:
                data = json.load(f)
                original_count = len(data.get('infractions', []))
                total_original += original_count
            
            print(f"   Infractions originales: {original_count}")
            print(f"   Facteur d'augmentation: {factor}")
            print(f"   Infractions attendues après: ~{original_count * (factor + 1)}")
            
            success = augmenter.augment_dataset(
                input_file=dataset,
                augmentation_factor=factor
            )
            
            if success:
                # Compter après augmentation
                with open(dataset, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    augmented_count = len(data.get('infractions', []))
                    total_augmented += augmented_count
                    added = augmented_count - original_count
                    print(f"\n   ✅ {added} nouvelles infractions ajoutées")
            
            results.append((dataset, success))
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrompu par l'utilisateur")
            break
        except Exception as e:
            print(f"\n❌ Erreur sur {dataset}: {str(e)}")
            results.append((dataset, False))
    
    # Résumé
    print("\n" + "="*70)
    print("📊 RÉSUMÉ FINAL")
    print("="*70)
    
    for dataset, success in results:
        status = "✅" if success else "❌"
        print(f"{status} {dataset}")
    
    if total_original > 0 and total_augmented > 0:
        total_added = total_augmented - total_original
        print(f"\n📈 STATISTIQUES GLOBALES:")
        print(f"   Datasets traités: {len([r for r in results if r[1]])}")
        print(f"   Infractions originales: {total_original}")
        print(f"   Infractions après augmentation: {total_augmented}")
        print(f"   Nouvelles infractions ajoutées: {total_added}")
        print(f"   Facteur moyen: {total_augmented / total_original:.2f}x")
    
    print("\n💡 Prochaines étapes:")
    print("   1. Les datasets ont été mis à jour dans leurs fichiers originaux")
    print("   2. Des backups ont été créés automatiquement")
    print("   3. Modifiez DATASET_PATH dans rag_chatbot.py si nécessaire")
    print("   4. Lancez: python rag_chatbot.py")
    print("="*70 + "\n")
    
    return 0

if __name__ == "__main__":
    exit(main())

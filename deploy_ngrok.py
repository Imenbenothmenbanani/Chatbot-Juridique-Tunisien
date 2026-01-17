"""
Script pour déployer automatiquement l'application Streamlit avec Ngrok
Utilisation: python deploy_ngrok.py
"""

import subprocess
import time
import sys
import os
import webbrowser
from threading import Thread

def check_ngrok():
    """Vérifie si Ngrok est installé"""
    try:
        result = subprocess.run(['ngrok', 'version'], 
                              capture_output=True, 
                              text=True, 
                              timeout=5)
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False

def check_streamlit():
    """Vérifie si Streamlit est installé"""
    try:
        result = subprocess.run(['streamlit', '--version'], 
                              capture_output=True, 
                              text=True, 
                              timeout=5)
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False

def start_streamlit(port=8501):
    """Lance Streamlit en arrière-plan"""
    print(f"🚀 Démarrage de Streamlit sur le port {port}...")
    
    # Vérifier quel fichier utiliser
    app_file = "streamlit_app.py"
    if not os.path.exists(app_file):
        app_file = "app.py"
        if not os.path.exists(app_file):
            print("❌ Erreur: Aucun fichier Streamlit trouvé (streamlit_app.py ou app.py)")
            return None
    
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", app_file, 
         "--server.port", str(port),
         "--server.headless", "true"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    # Attendre que Streamlit démarre
    time.sleep(5)
    
    if process.poll() is None:
        print(f"✅ Streamlit démarré sur http://localhost:{port}")
        return process
    else:
        print("❌ Erreur lors du démarrage de Streamlit")
        return None

def start_ngrok(port=8501, domain=None):
    """Lance Ngrok"""
    print("🌐 Création du tunnel Ngrok...")
    
    cmd = ["ngrok", "http", str(port)]
    if domain:
        cmd.extend(["--domain", domain])
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    # Attendre que Ngrok démarre
    time.sleep(3)
    
    if process.poll() is None:
        print("✅ Tunnel Ngrok créé")
        print("\n" + "="*70)
        print("📱 Votre application est accessible publiquement!")
        print("="*70)
        print("\n💡 Pour voir l'URL publique:")
        print("   1. Ouvrez http://localhost:4040 dans votre navigateur")
        print("   2. Ou vérifiez le terminal Ngrok")
        print("\n⚠️  Appuyez sur Ctrl+C pour arrêter")
        print("="*70 + "\n")
        return process
    else:
        print("❌ Erreur lors du démarrage de Ngrok")
        return None

def open_ngrok_dashboard():
    """Ouvre le dashboard Ngrok dans le navigateur"""
    time.sleep(2)
    try:
        webbrowser.open("http://localhost:4040")
    except:
        pass

def main():
    """Fonction principale"""
    print("\n" + "="*70)
    print("🚀 DÉPLOIEMENT AVEC NGROK")
    print("="*70)
    
    # Vérifications
    if not check_streamlit():
        print("❌ Streamlit n'est pas installé ou non accessible")
        print("   Installez avec: pip install streamlit")
        return 1
    
    if not check_ngrok():
        print("❌ Ngrok n'est pas installé ou non accessible")
        print("   Installez depuis: https://ngrok.com/download")
        print("   Configurez avec: ngrok config add-authtoken VOTRE_TOKEN")
        return 1
    
    # Demander le port
    try:
        port_input = input("\n👉 Port Streamlit (défaut: 8501): ").strip()
        port = int(port_input) if port_input else 8501
    except ValueError:
        port = 8501
    
    # Demander le domaine (optionnel)
    domain = None
    use_domain = input("👉 Utiliser un domaine Ngrok réservé? (o/n, défaut: n): ").strip().lower()
    if use_domain == 'o':
        domain = input("   Nom du domaine (ex: mon-chatbot.ngrok-free.app): ").strip()
        if not domain:
            domain = None
    
    # Lancer Streamlit
    streamlit_process = start_streamlit(port)
    if not streamlit_process:
        return 1
    
    # Lancer Ngrok
    ngrok_process = start_ngrok(port, domain)
    if not ngrok_process:
        streamlit_process.terminate()
        return 1
    
    # Ouvrir le dashboard Ngrok
    Thread(target=open_ngrok_dashboard, daemon=True).start()
    
    # Attendre l'interruption
    try:
        while True:
            time.sleep(1)
            # Vérifier que les processus tournent toujours
            if streamlit_process.poll() is not None:
                print("\n⚠️  Streamlit s'est arrêté")
                break
            if ngrok_process.poll() is not None:
                print("\n⚠️  Ngrok s'est arrêté")
                break
    except KeyboardInterrupt:
        print("\n\n🛑 Arrêt en cours...")
    
    # Nettoyage
    print("🧹 Arrêt des processus...")
    streamlit_process.terminate()
    ngrok_process.terminate()
    
    # Attendre la fin
    streamlit_process.wait(timeout=5)
    ngrok_process.wait(timeout=5)
    
    print("✅ Arrêt terminé")
    return 0

if __name__ == "__main__":
    exit(main())

import nltk
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize

class TextPreprocessor:
    def __init__(self):
        # Téléchargement sécurisé des ressources NLTK
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)

        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)

        # Import local pour éviter les bugs Streamlit
        from nltk.corpus import stopwords
        
        self.stop_words = set(stopwords.words('french'))
        # Mots vides juridiques
        self.stop_words.update([
            'article', 'loi', 'code', 'puni', 'est', 'sont', 
            'le', 'la', 'les', 'une', 'un', 'pour', 'dans', 
            'par', 'sur', 'aux', 'des', 'du', 'et', 'ou'
        ])
        
        self.stemmer = SnowballStemmer('french')

    def clean(self, text):
        """Nettoyage du texte : Tokenisation + Stopwords + Stemming"""
        if not isinstance(text, str) or not text:
            return ""
            
        try:
            tokens = word_tokenize(text.lower(), language='french')
        except:
            tokens = text.lower().split()
        
        # Filtrage et Stemming
        clean_tokens = [
            self.stemmer.stem(t) for t in tokens 
            if t.isalpha() and t not in self.stop_words
        ]
        
        return " ".join(clean_tokens)
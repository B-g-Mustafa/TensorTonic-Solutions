class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        
        """
        self.id_to_word[0] = self.pad_token
        self.word_to_id[self.pad_token] = 0

        self.id_to_word[1]=self.unk_token
        self.word_to_id[self.unk_token]=1

        self.id_to_word[2]=self.bos_token
        self.word_to_id[self.bos_token]=2

        self.id_to_word[3]=self.eos_token
        self.word_to_id[self.eos_token]=3
        self.vocab_size = 4

        # words = texts.split()
        unique_words = set()
        for text in texts:
            unique_words.update(text.lower().split())

        for word in sorted(unique_words):
            if word not in self.word_to_id:
                self.id_to_word[self.vocab_size] = word
                self.word_to_id[word] = self.vocab_size
                self.vocab_size += 1
        

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        arr= []
        words = text.split()
        for i in words:
            low_t = i.lower()
            if low_t in self.word_to_id:
                arr.append(self.word_to_id[low_t])
            else:
                arr.append(self.word_to_id[self.unk_token])
        return arr

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        arr= ''
        for i in ids:
            if i in self.id_to_word:
                arr+=' '+self.id_to_word[i]
            else:
                arr += " " + self.unk_token
        return arr.lstrip()

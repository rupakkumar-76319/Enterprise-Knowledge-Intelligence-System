from Developer.spilliting.base import FmjlLoader
from Developer.spilliting.fmjlSpilliting import FmjlSplitter
from Developer.data.config import DOCUMENT_PATH
from Stores.storage import save_chunks

def load_data(file_path):
    loader = FmjlLoader(file_path)
    docs= loader.load()
    print(f"Total page is : {len(docs)}")
    return docs

def docsSplitter(docs):
    textSplitter= FmjlSplitter(
        chunk_size= 600,
        chunk_overlap= 100,
        include_metadata_header= True,
    )
    chunks= textSplitter.split_documents(docs)
    print(f"Length of Chunk on the basis of FmjlSplitter: ", len(chunks))
    return chunks

if __name__== "__main__":
    raw_data= (DOCUMENT_PATH)
    docs=load_data(raw_data)
    chunks=docsSplitter(docs)
    save_chunks(chunks)
    print("Document Loaded and chunking successfully completed.")


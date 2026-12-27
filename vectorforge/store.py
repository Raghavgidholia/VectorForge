import numpy as np 

class VectorStore:
    def __init__(self,dim:int):
        if(dim<=0):
            raise ValueError("Dimension must be positive")

        self.dim=dim
        self.vectors=np.empty((0,dim),dtype=np.float32)
        self.ids=[]
        self.id_to_row={}


    def __contains__(self, vid):
        return vid in self.id_to_row

    def add(self, ids:list , vectors: np.ndarray):

        if not np.isfinite(vectors).all():
            raise ValueError("Vectors must contain only finite values")
        
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim!=2 or vectors.shape[1]!=self.dim :
            raise ValueError("Wrong vector dimension")

        if len(ids) != vectors.shape[0]:
            raise ValueError("No of vectors and IDs are different")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate IDs in batch")

        for vid in ids:
            if vid in self.id_to_row:
                raise ValueError("ID already exists")

        start = len(self.ids)
        self.vectors = np.vstack((self.vectors, vectors))

        for i, vid in enumerate(ids):
            self.ids.append(vid)
            self.id_to_row[vid] = start + i

    def get(self,vid):
        if vid not in self.id_to_row:
            raise KeyError("Id is not available")

        row=self.id_to_row[vid]
        return self.vectors[row].copy()

    def __len__(self):
        return len(self.ids)

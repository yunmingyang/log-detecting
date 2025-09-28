import chromadb


# Only support HttpClient for now
class DBAdapter:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.client = None
        self.collection = None

    def check_client_initialization(self):
        if not self.client:
            self.client = chromadb.HttpClient(host=self.host, port=self.port)

    def get_client(self):
        self.check_client_initialization()

        return self.client

    def get_collection(self, collection_name):
        self.check_client_initialization()

        self.collection = self.client.get_collection(collection_name)
        return self.collection

    def create_collection(self, collection_name):
        self.check_client_initialization()

        self.collection = self.client.create_collection(collection_name,
                                                        configuration={
                                                            "hnsw":{
                                                                "space": "cosine",
                                                                "ef_construction": 200
                                                            }
                                                        })
        return self.collection

    def list_collections(self):
        self.check_client_initialization()

        collection_list = self.client.list_collections()
        for c in collection_list:
            print(c.name)

    def remove_collection(self, collection_name):
        self.check_client_initialization()

        self.client.delete_collection(collection_name)
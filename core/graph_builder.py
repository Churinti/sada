import numpy as np

try:
    import networkx as nx
except ImportError:
    nx = None

class GraphBuilder:
    @staticmethod
    def build_networkx_graph(mapa_ast, pesos_camadas_matriz):
        """
        Gera um grafo NetworkX utilizando os pesos agregados
        da atenção e computa métricas topológicas de rede.
        """
        if nx is None:
            return None
            
        G = nx.DiGraph()
        
        # Adiciona nós baseados nos identificadores encontrados
        for nome, info in mapa_ast.items():
            G.add_node(nome, tipo=info["tipo"])
            
        # Adiciona arestas se houver atenção maior que zero
        identificadores = list(mapa_ast.keys())
        for src in identificadores:
            for dst in identificadores:
                if src == dst:
                    continue
                # Calcula a atenção média entre os tokens de src e dst
                indices_src = mapa_ast[src]["tokens_indices"]
                indices_dst = mapa_ast[dst]["tokens_indices"]
                
                pesos_conexao = []
                n_tokens = pesos_camadas_matriz.shape[0]
                for s in indices_src:
                    for d in indices_dst:
                        if s < n_tokens and d < n_tokens:
                            pesos_conexao.append(float(pesos_camadas_matriz[s, d]))
                            
                if pesos_conexao:
                    peso_medio = float(np.mean(pesos_conexao))
                    if peso_medio > 0:
                        G.add_edge(src, dst, weight=peso_medio)
                        
        return G

    @staticmethod
    def extrair_metricas_grafo(G):
        """
        Extrai estatísticas de centralidade (PageRank, Degree) e topologia de rede.
        """
        metricas = {
            "num_nos": 0,
            "num_arestas": 0,
            "densidade": 0.0,
            "centralidade_pagerank": {}
        }
        
        if G is None or nx is None:
            return metricas
            
        metricas["num_nos"] = G.number_of_nodes()
        metricas["num_arestas"] = G.number_of_edges()
        
        if G.number_of_nodes() > 0:
            metricas["densidade"] = nx.density(G)
            try:
                pagerank = nx.pagerank(G, weight="weight")
                metricas["centralidade_pagerank"] = {k: float(v) for k, v in pagerank.items()}
            except Exception:
                pass
                
        return metricas

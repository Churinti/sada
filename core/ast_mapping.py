import hashlib

try:
    from tree_sitter_language_pack import get_language
except Exception:  # pragma: no cover
    get_language = None

from tree_sitter import Language, Parser

# Mapeamento de linguagens suportadas para nomes canônicos do language-pack
LINGUAGENS_SUPORTADAS = {
    "python": "python",
    "py": "python",
    "java": "java",
    "typescript": "typescript",
    "ts": "typescript",
    "tsx": "tsx",
    "javascript": "javascript",
    "js": "javascript",
    "go": "go",
    "rust": "rust",
    "rs": "rust",
    "csharp": "csharp",
    "cs": "csharp",
    "c_sharp": "csharp",
    "cpp": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
    "hh": "cpp",
}

# Conjunto de nós que representam identificadores por linguagem
LANGUAGE_NODE_TYPES = {
    "python": {"identifier"},
    "java": {"identifier", "type_identifier"},
    "javascript": {"identifier", "property_identifier"},
    "typescript": {"identifier", "property_identifier", "type_identifier"},
    "tsx": {"identifier", "property_identifier", "type_identifier"},
    "go": {"identifier"},
    "rust": {"identifier", "type_identifier", "field_identifier", "scoped_identifier"},
    "csharp": {"identifier"},
    "cpp": {"identifier", "type_identifier", "field_identifier", "namespace_identifier", "qualified_identifier"},
}

# Fallback para Python usando o pacote dedicado (compatibilidade legada)
try:
    import tree_sitter_python as tspy_legacy
except Exception:  # pragma: no cover
    tspy_legacy = None


class ASTMapping:
    def __init__(self, language="python"):
        self.language_name = self._normalizar(language)
        self.language = self._obter_language(self.language_name)
        self.parser = Parser(self.language)
        self.node_types = LANGUAGE_NODE_TYPES.get(self.language_name, {"identifier"})

    @staticmethod
    def _normalizar(language):
        if language is None:
            return "python"
        chave = str(language).lower().lstrip(".")
        return LINGUAGENS_SUPORTADAS.get(chave, chave)

    @staticmethod
    def _obter_language(nome):
        # Tenta o language-pack primeiro (cobre todas as linguagens suportadas)
        if get_language is not None:
            try:
                return get_language(nome)
            except Exception:
                pass
        # Fallback legado para Python
        if nome == "python" and tspy_legacy is not None:
            return Language(tspy_legacy.language())
        raise ValueError(f"Linguagem não suportada: {nome}")

    @staticmethod
    def detectar_por_extensao(caminho):
        ext = str(caminho).lower().rsplit(".", 1)[-1] if "." in str(caminho) else ""
        mapa = {
            "py": "python",
            "java": "java",
            "ts": "typescript",
            "tsx": "tsx",
            "js": "javascript",
            "jsx": "javascript",
            "go": "go",
            "rs": "rust",
            "cs": "csharp",
            "cpp": "cpp",
            "cc": "cpp",
            "cxx": "cpp",
            "hpp": "cpp",
            "hh": "cpp",
        }
        return mapa.get(ext, "python")

    def parse_codigo(self, codigo_texto):
        codigo_bytes = codigo_texto.encode("utf-8") if isinstance(codigo_texto, str) else codigo_texto
        return self.parser.parse(codigo_bytes)

    def gerar_mapeamento(self, root_node, offsets):
        mapeamento = {}

        def visitar(node):
            if node.type in self.node_types:
                ast_inicio = node.start_byte
                ast_fim = node.end_byte
                try:
                    nome = node.text.decode("utf-8")
                except Exception:
                    nome = node.text.decode("utf-8", errors="replace")

                tipo_no = self._classificar_tipo(node, self.language_name)

                tokens_indices = []
                for idx, (tok_inicio, tok_fim) in enumerate(offsets):
                    if tok_inicio == 0 and tok_fim == 0:
                        continue
                    if tok_inicio >= ast_inicio and tok_fim <= ast_fim:
                        tokens_indices.append(idx)

                if tokens_indices and nome not in mapeamento:
                    mapeamento[nome] = {
                        "tokens_indices": tokens_indices,
                        "tipo": tipo_no,
                        "start_byte": ast_inicio,
                        "end_byte": ast_fim,
                    }

            for child in node.children:
                visitar(child)

        visitar(root_node)
        return mapeamento

    @staticmethod
    def _classificar_tipo(node, language="python"):
        tipo_no = "variable"
        parent = node.parent
        if parent is None:
            return tipo_no

        parent_type = str(parent.type).lower()
        lang = str(language).lower()

        # Função / método
        if ("function" in parent_type or "method" in parent_type or "func" in parent_type or "constructor" in parent_type or "local_function" in parent_type) and _is_name_child(node, parent):
            return "function"
        # Classe / struct / interface / enum / trait / mod / namespace / record
        if ("class" in parent_type or "struct" in parent_type or "interface" in parent_type or "enum" in parent_type or "trait" in parent_type or "mod" in parent_type or "namespace" in parent_type or "record" in parent_type or "union" in parent_type) and _is_name_child(node, parent):
            return "class"
        # Parâmetro
        if "parameter" in parent_type:
            return "parameter"
        if parent.parent is not None and "parameter" in str(parent.parent.type).lower():
            return "parameter"
        # Propriedade (C#)
        if "property" in parent_type:
            return "variable"
        # Rust: let binding / field
        if lang == "rust" and ("let" in parent_type or "field" in parent_type):
            return "variable"
        # C++: field declaration
        if lang == "cpp" and "field" in parent_type:
            return "variable"
        return tipo_no


def _is_name_child(node, parent):
    try:
        name = parent.child_by_field_name("name")
        if name is not None:
            return name == node
        decl = parent.child_by_field_name("declarator")
        if decl is not None:
            return decl == node or node in getattr(decl, "children", [])
    except Exception:
        pass
    return True

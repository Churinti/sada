# Publicar o SADA no Zenodo

## O que já está pronto
- `.zenodo.json` na raiz: metadados para o Zenodo.
- `CITATION.cff` na raiz: citação para o GitHub.

## Passos para publicar
1. Criar uma release no GitHub (ex.: `v1.0.2` já existe; se não, crie tag e release).
2. No Zenodo, entre em https://zenodo.org/account/settings/github/ e ative o repositório `Churinti/sada`.
3. Crie uma nova release no GitHub (ou re-publique a `v1.0.2`). O Zenodo cria o registro automaticamente e gera o DOI.
4. Copie o DOI gerado e:
   - Atualize `version` e `publication_date` em `.zenodo.json` se necessário.
   - Adicione o badge DOI no README.md e README.en.md:
     `[![DOI](https://zenodo.org/badge/DOI/<DOI>.svg)](https://doi.org/<DOI>)`
   - Commit e push.

## Campos para revisar antes de publicar
- `creators`: nome, afiliação e ORCID (deixe em branco se não tiver).
- `description`: pode ser substituída pela descrição do GitHub.
- `publication_date`: data da release.
- `version`: tag da release.

## Notas
- O Zenodo cria o DOI automaticamente na primeira release publicada após ativar a integração.
- Atualizações futuras geram novas versões com novo DOI (o DOI do conceito permanece).
- Não há whitepaper incluído; o registro usa o software e os READMEs como descrição.

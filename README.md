Análise Comparativa de Modelos de CNN para Classificação de Imagens


Um estudo comparativo abrangente de redes neurais convolucionais (CNNs) pré-treinadas para tarefas de classificação de imagens, avaliando desempenho, eficiência computacional e capacidade de generalização em múltiplos datasets.

Visão Geral do Projeto
Este projeto implementa e compara três arquiteturas de CNN state-of-the-art (AlexNet, ResNet18, MobileNetV2) em três datasets de benchmark (CIFAR-10, Fashion-MNIST, MNIST) para identificar estratégias ótimas de seleção de modelos para diferentes cenários de aplicação.

Principais Questões Abordadas:
Qual modelo oferece o melhor trade-off entre acurácia e eficiência?

Como os modelos generalizam em diferentes datasets?

Quais são os requisitos computacionais para implantação?

Começo Rápido

Pré-requisitos

bash
pip install -r requeriments.txt

bash

# Executar a análise comparativa completa
python main.py
O script irá automaticamente:

Baixar e pré-processar os datasets

Treinar e avaliar todos os modelos

Gerar visualizações abrangentes

Produzir relatórios detalhados de desempenho

Resumo dos Resultados

Modelo	Acurácia	Parâmetros	FLOPs	Melhor Caso de Uso
AlexNet	~85%	61M	~0.7G	Sistemas legados
ResNet18	~90%	11M	~1.8G	Aplicações de alta precisão
MobileNetV2	~88%	3.5M	~0.3G	Aplicações móveis/em tempo real


Metodologia


Modelos Comparados
AlexNet: CNN clássica (8 camadas)

ResNet18: Framework de aprendizado residual (18 camadas)

MobileNetV2: Arquitetura otimizada para mobile

Datasets
CIFAR-10: 60K imagens coloridas 32×32 em 10 classes de objetos

Fashion-MNIST: 70K itens de moda em tons de cinza 28×28

MNIST: 70K dígitos manuscritos 28×28

Métricas de Avaliação
Primárias: Acurácia, Precisão, Recall, F1-Score

Computacionais: Tempo de Inferência, Parâmetros, FLOPs

Eficiência: Acurácia por GFLOP

📈 Características Principais

Análise Abrangente: 3 modelos × 3 datasets = 9 experimentos

Visualização Automatizada: Curvas de treinamento, matrizes de confusão, comparações

Métricas Computacionais: FLOPs, contagem de parâmetros, tempos de inferência

Relatórios Profissionais: Análise técnica detalhada e insights


📁 Arquivos de Saída

*_analise_detalhada.png - Análise de treinamento (loss, acurácia, taxa de aprendizado)

*_matriz_confusao.png - Matrizes de confusão por modelo/dataset

comparacao_acuracia.png - Comparação de acurácia entre modelos

comparacao_eficiencia.png - Acurácia vs complexidade computacional

relatorio_final_completo.csv - Tabela completa de resultados

🔧 Detalhes Técnicos
Estratégia de Fine-tuning

python
# Adaptação do classificador personalizado
model.classifier[6] = nn.Linear(features, num_classes)  # AlexNet
model.fc = nn.Linear(features, num_classes)            # ResNet18
model.classifier[1] = nn.Linear(features, num_classes) # MobileNetV2


Configuração de Treinamento
Otimizador: Adam (lr=0.001, weight_decay=1e-4)

Épocas: 5 por modelo

Tamanho do Lote: 32

Tamanho da Imagem: 224×224 (redimensionado para modelos pré-treinados)

🤝 Contribuindo

Faça um fork do projeto

Crie uma branch para sua feature 

Commit suas mudanças 

Push para a branch 

Abra um Pull Request

📜 Licença
Este projeto é licenciado sob a Licença MIT - veja o arquivo LICENSE para detalhes.

🙏 Agradecimentos

Equipe PyTorch pelo excelente framework de deep learning

torchvision pelos modelos pré-treinados e datasets

Criadores dos datasets CIFAR-10, Fashion-MNIST e MNIST

📧 Contato

Ricardo Lyra - [Ricardolyra2009@gmail.com]

Link do Projeto: https://github.com/Lyraa-Dev/Visao-Computacional-Parte-1-N2
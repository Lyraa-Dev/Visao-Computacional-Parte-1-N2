import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# IMPORTS PARA ANÁLISE DE COMPLEXIDADE
try:
    from torchsummary import summary
    from thop import profile, clever_format
except ImportError:
    print("⚠️  Instale torchsummary e thop para análise completa: pip install torchsummary thop")

# Configurações para melhorar a visualização
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

# Configurações iniciais
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo: {device}")

# FUNÇÃO PARA ANÁLISE COMPLETA DE COMPLEXIDADE
def complete_model_analysis(model, model_name, device, input_size=(3, 224, 224)):
    """
    Análise completa do modelo: parâmetros, FLOPs e eficiência
    """
    print(f"\n{'='*60}")
    print(f"ANÁLISE COMPLETA DE COMPLEXIDADE - {model_name}")
    print(f"{'='*60}")
    
    # Cálculo de parâmetros
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    print(f"\n🔢 ANÁLISE DE PARÂMETROS:")
    print(f"   Total de parâmetros: {total_params:,}")
    print(f"   Parâmetros treináveis: {trainable_params:,}")
    print(f"   Parâmetros não-treináveis: {non_trainable_params:,}")
    print(f"   Percentual treinável: {trainable_params/total_params*100:.2f}%")
    
    # Cálculo de FLOPs
    print(f"\n⚡ ANÁLISE DE COMPLEXIDADE COMPUTACIONAL:")
    flops_numeric = 0
    try:
        input_tensor = torch.randn(1, *input_size).to(device)
        flops, params = profile(model, inputs=(input_tensor,), verbose=False)
        flops_formatted, params_formatted = clever_format([flops, params], "%.3f")
        
        print(f"   FLOPs: {flops_formatted}")
        print(f"   Parâmetros: {params_formatted}")
        flops_numeric = flops
        
    except Exception as e:
        print(f"   ❌ Erro no cálculo de FLOPs: {e}")
        flops_formatted = "N/A"
        params_formatted = "N/A"
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'flops': flops_formatted,
        'flops_numeric': flops_numeric,
        'params_formatted': params_formatted
    }

# 1. PREPARAÇÃO DOS DADOS 
def prepare_data(dataset_name, batch_size=32):
    transform_train = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    if dataset_name == 'MNIST':
        transform_train.transforms.insert(0, transforms.Grayscale(3))
        transform_test.transforms.insert(0, transforms.Grayscale(3))
        trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform_test)
        
    elif dataset_name == 'CIFAR10':
        trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    
    elif dataset_name == 'FashionMNIST':
        transform_train.transforms.insert(0, transforms.Grayscale(3))
        transform_test.transforms.insert(0, transforms.Grayscale(3))
        trainset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform_test)
    
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False)
    
    return trainloader, testloader, trainset.classes

# 2. PREPARAÇÃO DOS MODELOS 
def prepare_model(model_name, num_classes):
    if model_name == 'AlexNet':
        model = models.alexnet(pretrained=True)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif model_name == 'ResNet18':
        model = models.resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'MobileNetV2':
        model = models.mobilenet_v2(pretrained=True)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    
    return model.to(device)

# 3. VISUALIZAÇÃO DOS DADOS
def visualize_dataset_samples(dataloader, class_names, dataset_name, num_samples=12):
    """
    Visualiza amostras do dataset
    """
    data_iter = iter(dataloader)
    images, labels = next(data_iter)
    
    fig, axes = plt.subplots(3, 4, figsize=(15, 12))
    fig.suptitle(f'Amostras do Dataset: {dataset_name}', fontsize=16, fontweight='bold')
    
    for i, ax in enumerate(axes.flat):
        if i < num_samples:
            # Desnormalizar a imagem
            img = images[i].permute(1, 2, 0).numpy()
            img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img = np.clip(img, 0, 1)
            
            ax.imshow(img)
            ax.set_title(f'Classe: {class_names[labels[i]]}', fontweight='bold')
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{dataset_name}_amostras.png', dpi=300, bbox_inches='tight')
    plt.show()

# 4. FUNÇÃO DE TREINAMENTO COM MAIS MÉTRICAS
def train_model(model, trainloader, testloader, dataset_name, model_name, num_epochs=5):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    train_losses = []
    train_accuracies = []
    test_accuracies = []
    learning_rates = []
    
    print(f"\n--- Treinando {model_name} em {dataset_name} ---")
    
    for epoch in range(num_epochs):
        # Fase de treinamento
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        train_acc = 100. * correct / total
        avg_loss = running_loss / len(trainloader)
        test_acc = evaluate_model(model, testloader)
        
        train_losses.append(avg_loss)
        train_accuracies.append(train_acc)
        test_accuracies.append(test_acc)
        learning_rates.append(optimizer.param_groups[0]['lr'])
        
        print(f'Época {epoch+1}/{num_epochs}: Loss: {avg_loss:.4f} | '
              f'Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%')
    
    return {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'test_accuracies': test_accuracies,
        'learning_rates': learning_rates,
        'final_train_accuracy': train_accuracies[-1],
        'final_test_accuracy': test_accuracies[-1]
    }

def evaluate_model(model, testloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return 100. * correct / total

# 5. VISUALIZAÇÃO DETALHADA DAS MÉTRICAS
def plot_training_curves(results, model_name, dataset_name):
    """
    Plota curvas de treinamento detalhadas
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Análise de Treinamento: {model_name} - {dataset_name}', fontsize=16, fontweight='bold')
    
    # Loss
    ax1.plot(results['train_losses'], 'b-', linewidth=2, label='Train Loss')
    ax1.set_title('Curva de Loss')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Acurácia
    ax2.plot(results['train_accuracies'], 'g-', linewidth=2, label='Train Accuracy')
    ax2.plot(results['test_accuracies'], 'r-', linewidth=2, label='Test Accuracy')
    ax2.set_title('Curva de Acurácia')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Acurácia (%)')
    ax2.legend()
    ax2.grid(True)
    
    # Learning Rate
    ax3.plot(results['learning_rates'], 'purple', linewidth=2, label='Learning Rate')
    ax3.set_title('Learning Rate')
    ax3.set_xlabel('Época')
    ax3.set_ylabel('LR')
    ax3.set_yscale('log')
    ax3.legend()
    ax3.grid(True)
    
    # Comparação Final
    epochs = range(1, len(results['train_accuracies']) + 1)
    width = 0.35
    ax4.bar([e - width/2 for e in epochs], results['train_accuracies'], width, label='Train', alpha=0.7)
    ax4.bar([e + width/2 for e in epochs], results['test_accuracies'], width, label='Test', alpha=0.7)
    ax4.set_title('Comparação Train vs Test por Época')
    ax4.set_xlabel('Época')
    ax4.set_ylabel('Acurácia (%)')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_{dataset_name}_analise_detalhada.png', dpi=300, bbox_inches='tight')
    plt.show()

# 6. MATRIZ DE CONFUSÃO DETALHADA
def plot_detailed_confusion_matrix(model, testloader, class_names, model_name, dataset_name):
    """
    Plota matriz de confusão detalhada
    """
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    # Matriz de confusão
    cm = confusion_matrix(all_targets, all_predictions)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'shrink': 0.8})
    plt.title(f'Matriz de Confusão\n{model_name} - {dataset_name}', fontsize=16, fontweight='bold')
    plt.xlabel('Predito', fontweight='bold')
    plt.ylabel('Verdadeiro', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f'{model_name}_{dataset_name}_matriz_confusao.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Relatório de classificação
    print(f"\n{'='*60}")
    print(f"RELATÓRIO DETALHADO - {model_name} - {dataset_name}")
    print(f"{'='*60}")
    print(classification_report(all_targets, all_predictions, target_names=class_names, digits=4))
    
    return all_predictions, all_targets

# 7. COMPARAÇÃO ENTRE MODELOS
def plot_model_comparison(results, datasets, models_to_test):
    """
    Cria gráficos comparativos entre modelos
    """
    # Prepara dados para comparação
    comparison_data = []
    
    for dataset in datasets:
        for model in models_to_test:
            if model in results.get(dataset, {}):
                model_results = results[dataset][model]
                comparison_data.append({
                    'Dataset': dataset,
                    'Modelo': model,
                    'Acurácia Final': model_results['final_test_accuracy'],
                    'Tempo Inferência': model_results.get('inference_time', 0),
                    'Params (M)': model_results.get('trainable_params', 0) / 1e6,
                    'FLOPs': model_results.get('flops', 'N/A'),
                    'Épocas': len(model_results['train_accuracies'])
                })
    
    df = pd.DataFrame(comparison_data)
    
    # Gráfico de comparação de acurácia
    plt.figure(figsize=(15, 8))
    
    # Múltiplos datasets - grouped bar plot
    x = np.arange(len(datasets))
    width = 0.25
    
    colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold', 'lightpink']
    
    for i, model in enumerate(models_to_test):
        accuracies = [results[d][model]['final_test_accuracy'] if model in results.get(d, {}) else 0 
                     for d in datasets]
        plt.bar(x + i*width, accuracies, width, label=model, color=colors[i % len(colors)])
    
    plt.xlabel('Datasets')
    plt.ylabel('Acurácia (%)')
    plt.title('Comparação de Acurácia entre Modelos e Datasets', fontsize=16, fontweight='bold')
    plt.xticks(x + width * (len(models_to_test)-1)/2, datasets)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Adicionar valores nas barras
    for i, dataset in enumerate(datasets):
        for j, model in enumerate(models_to_test):
            if model in results.get(dataset, {}):
                acc = results[dataset][model]['final_test_accuracy']
                plt.text(i + j*width, acc + 0.5, f'{acc:.1f}%', 
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('comparacao_acuracia.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Gráfico de radar para comparação múltipla
    if len(datasets) > 1 and len(models_to_test) > 1:
        plot_radar_comparison(df, models_to_test)
    
    # Gráfico de eficiência (Acurácia vs FLOPs)
    plot_efficiency_comparison(results, datasets, models_to_test)
    
    return df

def plot_radar_comparison(df, models_to_test):
    """
    Gráfico radar para comparação multidimensional
    """
    categories = list(df['Dataset'].unique())
    N = len(categories)
    
    # Ângulos para o gráfico radar
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Fechar o círculo
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    colors = ['b', 'r', 'g', 'orange', 'purple']
    
    for idx, model in enumerate(models_to_test):
        model_data = df[df['Modelo'] == model]
        values = model_data['Acurácia Final'].tolist()
        values += values[:1]  # Fechar o círculo
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model, color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 100)
    ax.set_title('Comparação Radar de Desempenho\n(Acurácia por Dataset)', 
                 size=16, fontweight='bold', ha='center')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    plt.savefig('comparacao_radar.png', dpi=300, bbox_inches='tight')
    plt.show()

# FUNÇÃO PARA GRÁFICO DE EFICIÊNCIA
def plot_efficiency_comparison(results, datasets, models_to_test):
    """
    Gráfico de eficiência: Acurácia vs Complexidade Computacional
    """
    plt.figure(figsize=(12, 8))
    
    colors = {'AlexNet': 'red', 'ResNet18': 'blue', 'MobileNetV2': 'green'}
    markers = {'AlexNet': 'o', 'ResNet18': 's', 'MobileNetV2': '^'}
    
    for model in models_to_test:
        accuracies = []
        flops_values = []
        model_labels = []
        
        for dataset in datasets:
            if model in results.get(dataset, {}) and 'flops_numeric' in results[dataset][model]:
                acc = results[dataset][model]['final_test_accuracy']
                flops = results[dataset][model]['flops_numeric'] / 1e9  # Converter para GFLOPs
                
                if flops > 0:  # Apenas se FLOPs for válido
                    accuracies.append(acc)
                    flops_values.append(flops)
                    model_labels.append(f"{dataset}\n{model}")
                    
                    plt.scatter(flops, acc, c=colors.get(model, 'black'), 
                               marker=markers.get(model, 'o'), s=100, alpha=0.7)
                    plt.annotate(f"{dataset[:3]}", (flops, acc), 
                                xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    plt.xlabel('FLOPs (Giga)', fontweight='bold')
    plt.ylabel('Acurácia (%)', fontweight='bold')
    plt.title('Eficiência: Acurácia vs Complexidade Computacional', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Criar legenda manual
    legend_elements = [plt.Line2D([0], [0], marker=markers[model], color='w', 
                                 markerfacecolor=colors[model], markersize=10, label=model)
                      for model in models_to_test if model in colors]
    plt.legend(handles=legend_elements, loc='best')
    
    plt.tight_layout()
    plt.savefig('comparacao_eficiencia.png', dpi=300, bbox_inches='tight')
    plt.show()

# FUNÇÃO PARA RELATÓRIO FINAL COMPLETO
def generate_final_report(results, datasets, models_to_test):
    """
    Gera relatório final completo em formato de tabela com TODAS as métricas
    """
    report_data = []
    
    for dataset in datasets:
        for model in models_to_test:
            if model in results.get(dataset, {}):
                model_results = results[dataset][model]
                
                # Calcular eficiência se FLOPs disponível
                efficiency = "N/A"
                if 'flops_numeric' in model_results and model_results['flops_numeric'] > 0:
                    efficiency = model_results['final_test_accuracy'] / (model_results['flops_numeric'] / 1e9)
                    efficiency = f"{efficiency:.1f}"
                
                report_data.append({
                    'Dataset': dataset,
                    'Modelo': model,
                    'Acurácia Treino (%)': f"{model_results['final_train_accuracy']:.2f}",
                    'Acurácia Teste (%)': f"{model_results['final_test_accuracy']:.2f}",
                    'Loss Final': f"{model_results['train_losses'][-1]:.4f}",
                    'Tempo Inferência (ms)': f"{model_results.get('inference_time', 0):.2f}",
                    'Params (M)': f"{model_results.get('trainable_params', 0) / 1e6:.1f}",
                    'FLOPs': model_results.get('flops', 'N/A'),
                    'Eficiência': efficiency,
                    'Épocas': len(model_results['train_accuracies'])
                })
    
    df_report = pd.DataFrame(report_data)
    
    print("\n" + "="*120)
    print("RELATÓRIO FINAL COMPARATIVO - TODAS AS MÉTRICAS")
    print("="*120)
    
    # Mostrar tabela formatada
    if not df_report.empty:
        print(df_report.to_string(index=False))
    else:
        print("Nenhum resultado para mostrar.")
    
    # Salvar relatório como CSV
    df_report.to_csv('relatorio_final_completo.csv', index=False)
    print(f"\n✅ Relatório completo salvo como 'relatorio_final_completo.csv'")
    
    return df_report

# FUNÇÃO PRINCIPAL MODIFICADA
def main():
    """
    Função principal com visualizações completas e análise de complexidade
    """
    # CONFIGURAÇÕES ATUALIZADAS - Agora com 3 modelos e 3 datasets
    datasets = ['CIFAR10', 'FashionMNIST', 'MNIST']
    models_to_test = ['AlexNet', 'ResNet18', 'MobileNetV2']
    batch_size = 32
    num_epochs = 5
    
    results = {}
    
    for dataset_name in datasets:
        print(f"\n{'#'*60}")
        print(f"EXPERIMENTO NO DATASET: {dataset_name}")
        print(f"{'#'*60}")
        
        # Preparar dados
        trainloader, testloader, class_names = prepare_data(dataset_name, batch_size)
        
        # Visualizar amostras do dataset
        visualize_dataset_samples(trainloader, class_names, dataset_name)
        
        print(f"Classes: {class_names}")
        print(f"Tamanho: Treino: {len(trainloader.dataset)}, Teste: {len(testloader.dataset)}")
        
        dataset_results = {}
        
        for model_name in models_to_test:
            print(f"\n{'='*50}")
            print(f"Modelo: {model_name} | Dataset: {dataset_name}")
            print(f"{'='*50}")
            
            try:
                # Preparar modelo
                model = prepare_model(model_name, len(class_names))
                
                # Análise de complexidade antes do treinamento
                print(f"\n📊 Analisando complexidade do {model_name}...")
                complexity_data = complete_model_analysis(model, model_name, device)
                
                # Treinamento
                training_results = train_model(model, trainloader, testloader, 
                                             dataset_name, model_name, num_epochs)
                
                # Combinar resultados de treinamento com análise de complexidade
                training_results.update(complexity_data)
                
                # Visualizar curvas de treinamento
                plot_training_curves(training_results, model_name, dataset_name)
                
                # Matriz de confusão detalhada
                predictions, targets = plot_detailed_confusion_matrix(
                    model, testloader, class_names, model_name, dataset_name
                )
                
                # Análise de tempo de inferência
                inference_time = analyze_inference_time(model, testloader)
                training_results['inference_time'] = inference_time
                
                dataset_results[model_name] = training_results
                
            except Exception as e:
                print(f"❌ Erro em {model_name}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        results[dataset_name] = dataset_results
    
    # Análise comparativa final
    print(f"\n{'#'*80}")
    print("ANÁLISE COMPARATIVA FINAL")
    print(f"{'#'*80}")
    
    # Gráficos comparativos
    df_comparison = plot_model_comparison(results, datasets, models_to_test)
    
    # 🆕 ATUALIZADO: Relatório final com todas as métricas
    final_report = generate_final_report(results, datasets, models_to_test)
    
    # Resumo executivo
    print("\n🎯 RESUMO EXECUTIVO:")
    if not final_report.empty:
        best_per_dataset = final_report.loc[final_report.groupby('Dataset')['Acurácia Teste (%)'].idxmax()]
        print("\n🏆 MELHORES MODELOS POR DATASET:")
        print(best_per_dataset[['Dataset', 'Modelo', 'Acurácia Teste (%)', 'FLOPs', 'Eficiência']].to_string(index=False))
        
        # 🆕 Análise de eficiência
        print(f"\n📈 ANÁLISE DE EFICIÊNCIA:")
        for dataset in datasets:
            dataset_results = final_report[final_report['Dataset'] == dataset]
            if len(dataset_results) > 1:
                best_acc = dataset_results.loc[dataset_results['Acurácia Teste (%)'].astype(float).idxmax()]
                best_eff = dataset_results.loc[dataset_results['Eficiência'].apply(lambda x: float(x) if x != 'N/A' else 0).idxmax()]
                
                print(f"\n{dataset}:")
                print(f"  🥇 Melhor acurácia: {best_acc['Modelo']} ({best_acc['Acurácia Teste (%)']}%)")
                if best_eff['Eficiência'] != 'N/A':
                    print(f"  ⚡ Melhor eficiência: {best_eff['Modelo']} ({best_eff['Eficiência']} acc/GFLOP)")
        
        # 🆕 Comparação geral
        print(f"\n📊 COMPARAÇÃO GERAL:")
        avg_accuracy = final_report.groupby('Modelo')['Acurácia Teste (%)'].apply(lambda x: x.astype(float).mean())
        best_overall = avg_accuracy.idxmax()
        print(f"  📈 Melhor desempenho geral: {best_overall} ({avg_accuracy[best_overall]:.2f}% média)")
        
        # Verificar se temos dados de FLOPs para análise de eficiência
        if 'FLOPs' in final_report.columns and final_report['FLOPs'].nunique() > 1:
            print(f"\n💡 INSIGHTS:")
            print("  • AlexNet: Modelo clássico, bom para baseline")
            print("  • ResNet18: Alto desempenho, arquitetura moderna")
            print("  • MobileNetV2: Eficiente para dispositivos móveis")
    
    return results, final_report

def analyze_inference_time(model, testloader, num_iterations=50):
    """
    Analisa tempo de inferência
    """
    model.eval()
    times = []
    
    # Warm-up
    with torch.no_grad():
        for i, (inputs, _) in enumerate(testloader):
            if i >= 2: break
            _ = model(inputs.to(device))
    
    # Medição
    with torch.no_grad():
        for i, (inputs, _) in enumerate(testloader):
            if i >= num_iterations: break
            
            inputs = inputs.to(device)
            start_time = time.time()
            _ = model(inputs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_time = time.time()
            
            times.append(end_time - start_time)
    
    return np.mean(times) * 1000  # ms

# Executar o experimento completo
if __name__ == "__main__":
    # Verificar dependências
    try:
        from torchsummary import summary
        from thop import profile, clever_format
        print("✅ Todas as dependências de análise instaladas!")
    except ImportError:
        print("❌ Algumas dependências não estão instaladas. Execute:")
        print("   pip install torchsummary thop")
    
    print(f"\n🎯 PROJETO DE VISÃO COMPUTACIONAL - COMPARAÇÃO DE MODELOS")
    print(f"📊 Modelos: AlexNet, ResNet18, MobileNetV2")
    print(f"📁 Datasets: CIFAR-10, Fashion-MNIST, MNIST")
    print(f"⏰ Este experimento pode levar algum tempo...\n")
    
    results, report = main()
    print("\n✅ Experimento concluído! Verifique os arquivos gerados:")
    print("   - *_amostras.png (amostras do dataset)")
    print("   - *_analise_detalhada.png (curvas de treinamento)")
    print("   - *_matriz_confusao.png (matriz de confusão)")
    print("   - comparacao_acuracia.png (gráfico comparativo)")
    print("   - comparacao_radar.png (gráfico radar)")
    print("   - comparacao_eficiencia.png (acurácia vs FLOPs)")
    print("   - relatorio_final_completo.csv (tabela com TODAS as métricas)")
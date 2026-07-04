import numpy as np
import matplotlib.pyplot as plt

resultados = {
    'CNN Baseline': {
        'acuracia':  0.7578,
        'tempo_min': 322.9,
        'epocas':    20,
    },
    'MobileNetV2': {
        'acuracia':  0.9189,
        'tempo_min': 112.7,
        'epocas':    20,
    },
    'ResNet50': {
        'acuracia':  0.270,
        'tempo_min': 535.7,
        'epocas':    20,
    },
}

nomes  = list(resultados.keys())
accs   = [resultados[m]['acuracia'] * 100 for m in nomes]
tempos = [resultados[m]['tempo_min']       for m in nomes]
cores  = ['#4C72B0', '#55A868', '#C44E52']

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Acurácia
bars = axes[0].bar(nomes, accs, color=cores, edgecolor='white', linewidth=1.5)
axes[0].set_title('Acurácia no Teste (%)', fontweight='bold', fontsize=13)
axes[0].set_ylabel('Acurácia (%)')
axes[0].set_ylim(0, 100)
for bar, v in zip(bars, accs):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5, f'{v:.1f}%',
                 ha='center', fontweight='bold')

# Tempo
bars2 = axes[1].bar(nomes, tempos, color=cores, edgecolor='white', linewidth=1.5)
axes[1].set_title('Tempo de Treinamento (min)', fontweight='bold', fontsize=13)
axes[1].set_ylabel('Tempo (minutos)')
for bar, v in zip(bars2, tempos):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 2, f'{v:.1f}min',
                 ha='center', fontweight='bold')

plt.suptitle('Comparação entre os Modelos – E-Waste Vision 18',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('comparacao_modelos.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvo: comparacao_modelos.png")

# Tabela no terminal
print("\n" + "="*60)
print("       TABELA COMPARATIVA – RESULTADOS FINAIS")
print("="*60)
print(f"{'Modelo':<20} {'Acurácia':>12} {'Tempo (min)':>13}")
print("-"*60)
for nome in nomes:
    r = resultados[nome]
    print(f"{nome:<20} {r['acuracia']*100:>11.2f}% {r['tempo_min']:>12.1f}")
print("="*60)

melhor = max(resultados, key=lambda m: resultados[m]['acuracia'])
print(f"\n Melhor modelo: {melhor} ({resultados[melhor]['acuracia']*100:.2f}%)")

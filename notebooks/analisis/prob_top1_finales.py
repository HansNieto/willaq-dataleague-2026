"""Probabilidad de quedar 1.º con los finales que SÍ marcamos (vie 4 dic, ~6 pm; el usuario nota que analisis/prob_top1.py usaba el
público de envio33, que no es final). Nuestro privado = el mejor de envio35, envio39 y envio42, cada uno desde su propio público.
Cada final: privado = su público + desvío común del equipo + desvío propio (chico: son casi-clones). El desvío propio sale del
parecido con envio33 en septiembre: sd de la diferencia en un 30% ~ 0.0057 x raíz(1 - spearman) (medido en agosto), x raíz(1 + 3/7).
Rivales: su público + su desvío. Público a las 5:55 pm. Correr desde la raíz:  python analisis/prob_top1_finales.py"""
import numpy as np

FIN = {'envio35': (0.729171, 0.99969), 'envio39': (0.729025, 0.99922), 'envio42': (0.728906, 0.99808)}   # (público, spearman con envio33)
LB = {'Deepthink': 0.729353, 'Wiskiti': 0.728921, 'Liunks': 0.728880, 'Datateros': 0.728622, 'DataTech': 0.727840, 'MONOS': 0.727525,
      'BLAD 26': 0.726495, 'hipergalaticos': 0.725772, 'CHICHOS': 0.723665, '404': 0.723460, 'Ctrl Sur': 0.723400}
# corrección por agosto (privado esperado de cada final contra lo que dice su público), escenario optimista: punto medio
# entre la estimación con h1 y con agosto completo (DOCUMENTACION_RETO1.md, finales): envio35 +0.00008, envio39 +0.00020, envio42 +0.00017
AJ = {'envio35': 0.00008, 'envio39': 0.00020, 'envio42': 0.00017}
F = np.sqrt(1 + 3 / 7)   # del ruido en el 30% al ruido del privado dado el público
pub = np.array([v[0] for v in FIN.values()]); sp = np.array([v[1] for v in FIN.values()])
s_prop = 0.0057 * np.sqrt(1 - sp) * F
riv = np.array(list(LB.values()))
rng = np.random.default_rng(5); N = 300000
for esc, aj in (('base (cada final vale su público)', np.zeros(3)), ('con la corrección de agosto', np.array(list(AJ.values())))):
    for sd in (0.0006, 0.0010, 0.0013):
        su = sd * F / np.sqrt(2)
        u0 = rng.normal(0, su, N)
        nuestros = pub[None, :] + aj[None, :] + u0[:, None] + rng.normal(0, 1, (N, 3)) * s_prop[None, :]
        mejor = nuestros.max(1); cual = nuestros.argmax(1)
        rivales = riv[None, :] + rng.normal(0, su, (N, len(riv)))
        pos = 1 + (rivales > mejor[:, None]).sum(1)
        print('%-36s sd %.4f: P(1.º) %.2f | 2.º %.2f | top 3 %.2f | top 5 %.2f | top 10 %.3f | ganarle a Deepthink %.2f | final que cuenta: %s' % (
            esc, sd, (pos == 1).mean(), (pos == 2).mean(), (pos <= 3).mean(), (pos <= 5).mean(), (pos <= 10).mean(),
            (mejor > rivales[:, 0]).mean(), ' '.join('%s %.0f%%' % (k[5:], 100 * (cual == i).mean()) for i, k in enumerate(FIN))))

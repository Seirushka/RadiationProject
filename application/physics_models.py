import numpy as np


class CrossSection:
    """Класс, инкапсулирующий параметры и формулы сечений ОРЭ."""
    def __init__(self, sigma_0, L0, k=10.0,
                 W=None, S=1.5, w_model='memory',
                 sigma_p0=None, Ep0=None,
                 model='CASRAD'):
        """
        Инициализация параметров.
        
        :param sigma_sh: Сечение насыщения для ионов (см^2/бит)
        :param L0: Пороговая ЛПЭ для ионов (МэВ·см^2/г)
        :param k: Коэффициент в экспоненте (по умолчанию 10.0)
        :param W: Параметр W для Вейбулла (если None, считается автоматически)
        :param S: Параметр S для Вейбулла (по умолчанию 1.5)
        :param w_model: Способ авторасчета W, если W=None:
                        'memory' - для БИС памяти
                        'broad' - для широкого круга БИС
        :param sigma_p0: Сечение насыщения для протонов (см^2/бит)
        :param Ep0: Пороговая энергия протонов (МэВ)
        :param model: Формула
        """
        self.sigma_0 = sigma_0
        self.L0 = L0
        self.k = k
        
        self.W = W
        self.S = S
        self.w_model = w_model
        
        self.sigma_p0 = sigma_p0
        self.Ep0 = Ep0
        
        self.model = model

    def sigma_ion(self, L):
        """Аппроксимация сечения ОРЭ по ионам."""
        L = np.asarray(L, dtype=float)
        result = np.zeros_like(L)
        mask = L >= self.L0

        if not np.any(mask):
            return result

        if self.model == 'CASRAD':
            result[mask] = self.sigma_0 * np.exp(-self.k * self.L0 / L[mask])
        elif self.model == 'Weibull':
            if self.W is not None:
                W = self.W
            else:
                if self.w_model == 'memory':
                    W = 9.135789 + 1.400938 * self.L0 - 0.0116448 * self.L0 ** 2
                else:
                    safe_L0 = max(self.L0, 1e-5)
                    W = 15 * safe_L0 ** 0.5 * (10 / self.sigma_0) ** 0.22
            if W <= 0: W = 1.0
            result[mask] = self.sigma_0 * (1.0 - np.exp(-(((L[mask] - self.L0) / W) ** self.S)))
        
        return result

    def sigma_proton(self, E):
        """Формула Бендела - аппроксимация сечения ОРЭ по протонам."""
        E = np.asarray(E, dtype=float)
        result = np.zeros_like(E)
        mask = E >= self.Ep0

        if np.any(mask):
            part1 = np.sqrt(np.sqrt(18.0 / self.Ep0) * (E[mask] - self.Ep0))
            part2 = 1.0 - np.exp(-0.18 * part1)
            result[mask] = self.sigma_p0 * (part2 ** 4)

        return result

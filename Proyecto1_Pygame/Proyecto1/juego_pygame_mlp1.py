import os
import csv
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pygame
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  

BASE_W, BASE_H = 1080, 720
WINDOW_FRACTION = 0.97
EXTRA_SCALE = 1.1


@dataclass
class Sample:
    velocidad_bala: float
    distancia: float
    bala_y: float  
    h1: int  
    h2: int  
    h3: int  
    h4: int  
    h5: int
    h6: int
    h7: int   
    h8: int   
    accion: int    

class Juego:
    def __init__(self) -> None:
        pygame.init()
        self._flags = 0
        self._fullscreen = False
        start_w, start_h = BASE_W, BASE_H
        self.pantalla = pygame.display.set_mode((start_w, start_h), self._flags)
        pygame.display.set_caption("IA: Clonación con 8 Frames de Memoria")

        self.BLANCO = (255, 255, 255)
        self.NEGRO = (0, 0, 0)
        self.GRIS = (200, 200, 200)
        self.AMARILLO = (255, 220, 120)

        self.corriendo = True
        self.modo_auto = False
        self.en_menu = True  
        self.datos_modelo: List[Sample] = []
        self.modelo: Optional[MLPClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.modelo_entrenado = False
        self.priors_mlp: Optional[np.ndarray] = None
        self.clase_unica_mlp: Optional[int] = None
        self.arbol: Optional[DecisionTreeClassifier] = None
        self.arbol_entrenado = False
        self.priors_arbol: Optional[np.ndarray] = None
        self.clase_unica_arbol: Optional[int] = None
        self.usar_arbol = False
        
        
        self.memoria_acciones = [0] * 8

        self.w, self.h = start_w, start_h
        self.scale = 1.0
        self._apply_resolution(start_w, start_h, reset_positions=True)
        self._reset_estado_juego()

    def _apply_resolution(self, w: int, h: int, reset_positions: bool) -> None:
        self.w, self.h = int(w), int(h)
        self.scale = max(1.0, min(self.w / BASE_W, self.h / BASE_H) * EXTRA_SCALE)
        
        self.margin = int(50 * self.scale)
        self.ground_y = self.h - int(100 * self.scale)
        self.player_size_normal = (int(32 * self.scale), int(48 * self.scale))
        self.player_size_agachado = (int(32 * self.scale), int(24 * self.scale))
        self.bullet_size = (int(32 * self.scale), int(32 * self.scale))
        self.ship_size = (int(64 * self.scale), int(64 * self.scale))
        
        self.salto_vel_inicial = 16 * self.scale
        self.gravedad = 1 * self.scale
        self.fuente = pygame.font.SysFont("Arial", int(24 * self.scale))
        self.fuente_chica = pygame.font.SysFont("Arial", int(18 * self.scale))

        self._cargar_assets()

        if reset_positions:
            self.jugador = pygame.Rect(self.margin, self.ground_y, self.player_size_normal[0], self.player_size_normal[1])
            self.bala = pygame.Rect(self.w, self.ground_y, self.bullet_size[0], self.bullet_size[1])
            self.nave = pygame.Rect(self.w - int(100 * self.scale), self.ground_y, self.ship_size[0], self.ship_size[1])

    def _cargar_assets(self) -> None:
        def safe_load(path: str, size: Tuple[int, int], color=(200, 200, 200, 255)) -> pygame.Surface:
            try:
                img = pygame.image.load(path).convert_alpha()
                return pygame.transform.smoothscale(img, size)
            except:
                s = pygame.Surface(size, pygame.SRCALPHA); s.fill(color); return s

        base = os.path.dirname(__file__)

        
        spritesheet = pygame.image.load(os.path.join(base, "assets/sprites/player1.png")).convert_alpha()
        sheet_width, sheet_height = spritesheet.get_size()
        frame_width = sheet_width // 4

        self.jugador_frames = []
        for i in range(4):
            frame_rect = pygame.Rect(i * frame_width, 0, frame_width, sheet_height)
            frame = spritesheet.subsurface(frame_rect).copy()
            frame = pygame.transform.smoothscale(frame, self.player_size_normal)
            self.jugador_frames.append(frame)

       
        self.jugador_frames = self.jugador_frames * 2

        self.jugador_agachado_img = pygame.transform.smoothscale(self.jugador_frames[0], self.player_size_agachado)
        self.bala_frames = [safe_load(os.path.join(base, f"assets/sprites/proyectil_frame_{i}.png"), self.bullet_size, (160, 120, 255)) for i in range(1, 4)]
        self.fondo_img = safe_load(os.path.join(base, "assets/game/fondo3.png"), (self.w, self.h), (40, 40, 40))
        self.nave_img = safe_load(os.path.join(base, "assets/game/enemigo_frame_1.png"), self.ship_size, (140, 255, 200))

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            w = info.current_w or self.w 
            h = info.current_h or self.h
            self.pantalla = pygame.display.set_mode((w, h), pygame.FULLSCREEN)
            self._apply_resolution(w, h, reset_positions=True)
        else:
            self.pantalla = pygame.display.set_mode((BASE_W, BASE_H), self._flags)
            self._apply_resolution(BASE_W, BASE_H, reset_positions=True)
        self._reset_estado_juego()

    def _reset_estado_juego(self) -> None:
        self.jugador.height = self.player_size_normal[1]
        self.jugador.y = self.ground_y
        self.bala_disparada = False
        self.salto = False
        self.agachado = False
        self.en_suelo = True
        self.salto_vel = self.salto_vel_inicial
        self.fondo_x1, self.fondo_x2 = 0, self.w
        self.memoria_acciones = [0] * 8 

    def _reset_modelo(self) -> None:
        self.modelo = None
        self.scaler = None
        self.modelo_entrenado = False
        self.priors_mlp = None
        self.clase_unica_mlp = None
        self.arbol = None
        self.arbol_entrenado = False
        self.priors_arbol = None
        self.clase_unica_arbol = None

    def exportar_datos_csv(self) -> str:
        if not self.datos_modelo: return "No hay datos para exportar."
        base = os.path.dirname(__file__)
        ruta = os.path.join(base, "datos_mlp.csv")
        try:
            with open(ruta, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["velocidad_bala", "distancia", "bala_y", "h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "accion"])
                for s in self.datos_modelo:
                    writer.writerow([s.velocidad_bala, s.distancia, s.bala_y, s.h1, s.h2, s.h3, s.h4, s.h5, s.h6, s.h7, s.h8, s.accion])
        except Exception as e:
            return f"Error al guardar CSV: {e}"
        return f"CSV guardado en datos_mlp.csv ({len(self.datos_modelo)} filas)."

    def graficar_datos_2d(self) -> str:
        if not self.datos_modelo: return "No hay datos para graficar."
        try:
            xs = [s.distancia for s in self.datos_modelo]
            ys = [s.bala_y for s in self.datos_modelo]
            colores = {0: "gray", 1: "red", 2: "green"}
            cs = [colores.get(int(s.accion), "blue") for s in self.datos_modelo]

            plt.close("Datos MLP - 2D")
            fig = plt.figure("Datos MLP - 2D", figsize=(8, 6))
            ax = fig.add_subplot(111)
            ax.scatter(xs, ys, c=cs, alpha=0.6, edgecolors="k", s=30)
            ax.set_xlabel("Distancia jugador-bala")
            ax.set_ylabel("Altura de la bala (Y)")
            ax.set_title("Datos MLP (Gris=Nada, Rojo=Salto, Verde=Agacharse)")
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            return "Gráfica 2D cerrada. Volviendo al menú."
        except Exception as e:
            return f"Error al graficar 2D: {e}"

    def graficar_datos_3d(self) -> str:
        if not self.datos_modelo: return "No hay datos para graficar."
        try:
            xs = [s.distancia for s in self.datos_modelo]
            ys = [s.velocidad_bala for s in self.datos_modelo]
            zs = [s.bala_y for s in self.datos_modelo]
            colores = {0: "gray", 1: "red", 2: "green"}
            cs = [colores.get(int(s.accion), "blue") for s in self.datos_modelo]

            plt.close("Datos MLP - 3D")
            fig = plt.figure("Datos MLP - 3D", figsize=(8, 6))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(xs, ys, zs, c=cs, alpha=0.6, edgecolors="k", s=30)
            ax.set_xlabel("Distancia")
            ax.set_ylabel("Velocidad bala")
            ax.set_zlabel("Altura bala (Y)")
            ax.set_title("Espacio de Características 3D")
            plt.tight_layout()
            plt.show()
            return "Gráfica 3D cerrada. Volviendo al menú."
        except Exception as e:
            return f"Error al graficar 3D: {e}"

    def disparar_bala(self) -> None:
        if not self.bala_disparada:
            opciones_velocidad = [-10, -16, -24] 
            self.velocidad_bala = int(random.choice(opciones_velocidad) * self.scale)
            
            tipo_bala = random.randint(1, 3)
            
            if tipo_bala == 1: self.bala.y = self.ground_y + int(32 * self.scale)  
            elif tipo_bala == 2: self.bala.y = self.ground_y + int(8 * self.scale)  
            else: self.bala.y = self.ground_y - int(25 * self.scale)
                
            self.bala.x = self.w
            self.bala_disparada = True

    def iniciar_salto(self) -> None:
        if self.en_suelo and not self.agachado:
            self.salto = True
            self.en_suelo = False

    def manejar_fisica(self) -> None:
        if self.salto:
            self.jugador.y -= int(self.salto_vel)
            self.salto_vel -= self.gravedad
            if self.jugador.y >= self.ground_y:
                self.jugador.y = self.ground_y
                self.salto = False
                self.salto_vel = self.salto_vel_inicial
                self.en_suelo = True
        
        if self.agachado and self.en_suelo:
            self.jugador.height = self.player_size_agachado[1]
            self.jugador.y = self.ground_y + (self.player_size_normal[1] - self.player_size_agachado[1])
        elif not self.salto:
            self.jugador.height = self.player_size_normal[1]
            self.jugador.y = self.ground_y

    def registrar_datos(self, accion_manual: int) -> None:
        if self.bala_disparada:
            vel = float(self.velocidad_bala)
            dist = float(self.bala.x - self.jugador.x)
            alt = float(self.bala.y)
            if dist < -self.w: return 
        else:
            vel = 0.0
            dist = float(self.w * 2) 
            alt = float(self.ground_y)
            
        self.datos_modelo.append(Sample(
            velocidad_bala=vel,
            distancia=dist,
            bala_y=alt,
            h1=float(self.memoria_acciones[0]),
            h2=float(self.memoria_acciones[1]),
            h3=float(self.memoria_acciones[2]),
            h4=float(self.memoria_acciones[3]),
            h5=float(self.memoria_acciones[4]),
            h6=float(self.memoria_acciones[5]),
            h7=float(self.memoria_acciones[6]),
            h8=float(self.memoria_acciones[7]),
            accion=accion_manual
        ))

    def entrenar_modelo(self) -> Tuple[bool, str]:
        if len(self.datos_modelo) < 150:
            return False, f"Faltan datos ({len(self.datos_modelo)}/150). Juega en Manual."

        X = [[s.velocidad_bala, s.distancia, s.bala_y, s.h1, s.h2, s.h3, s.h4, s.h5, s.h6, s.h7, s.h8] for s in self.datos_modelo]
        y = [s.accion for s in self.datos_modelo]

        conteos = {0: 0, 1: 0, 2: 0}
        for a in y: conteos[a] += 1
        info = f"Dataset: Nada={conteos[0]}, Salto={conteos[1]}, Agacharse={conteos[2]}"

        if len(set(y)) < 2:
            self.clase_unica_mlp = int(y[0])
            self.modelo_entrenado = True
            return True, f"¡Clonación Lista! Similitud: 100.0% | {info}"

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.modelo = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="lbfgs",
            alpha=1e-4,
            max_iter=2000,
            random_state=42
        )

        self.modelo.fit(X_scaled, y)
        self.modelo_entrenado = True
        priors = np.array([conteos[c] for c in self.modelo.classes_], dtype=float)
        self.priors_mlp = priors / priors.sum()
        acc = self.modelo.score(X_scaled, y)
        return True, f"¡Clonación Lista! Similitud: {acc*100:.1f}% | {info}"

    def decision_auto(self) -> int:
        if not self.modelo_entrenado: return 0
        if self.clase_unica_mlp is not None: return self.clase_unica_mlp

        if self.bala_disparada:
            vel = float(self.velocidad_bala)
            dist = float(self.bala.x - self.jugador.x)
            alt = float(self.bala.y)
        else:
            vel = 0.0
            dist = float(self.w * 2)
            alt = float(self.ground_y)
            
        X = [[vel, dist, alt, 
              float(self.memoria_acciones[0]), 
              float(self.memoria_acciones[1]), 
              float(self.memoria_acciones[2]), 
              float(self.memoria_acciones[3]),
              float(self.memoria_acciones[4]),
              float(self.memoria_acciones[5]),
              float(self.memoria_acciones[6]),
              float(self.memoria_acciones[7])]]
              
        Xs = self.scaler.transform(X)
        proba = self.modelo.predict_proba(Xs)[0]
        posterior = proba * self.priors_mlp
        posterior = posterior / posterior.sum()
        idx = int(np.random.choice(len(posterior), p=posterior))
        return int(self.modelo.classes_[idx])

    def entrenar_arbol(self) -> Tuple[bool, str]:
        if len(self.datos_modelo) < 150:
            return False, f"Faltan datos ({len(self.datos_modelo)}/150). Juega en Manual."

        X = [[s.velocidad_bala, s.distancia, s.bala_y, s.h1, s.h2, s.h3, s.h4, s.h5, s.h6, s.h7, s.h8] for s in self.datos_modelo]
        y = [s.accion for s in self.datos_modelo]

        conteos = {0: 0, 1: 0, 2: 0}
        for a in y: conteos[a] += 1
        info = f"Dataset: Nada={conteos[0]}, Salto={conteos[1]}, Agacharse={conteos[2]}"

        if len(set(y)) < 2:
            self.clase_unica_arbol = int(y[0])
            self.arbol_entrenado = True
            return True, f"Arbol entrenado! Precision: 100.0% | {info}"

        self.arbol = DecisionTreeClassifier(max_depth=5, random_state=42)
        self.arbol.fit(X, y)
        self.arbol_entrenado = True
        priors = np.array([conteos[c] for c in self.arbol.classes_], dtype=float)
        self.priors_arbol = priors / priors.sum()
        acc = self.arbol.score(X, y)
        return True, f"Arbol entrenado! Precision: {acc*100:.1f}% | {info}"

    def decision_auto_arbol(self) -> int:
        if not self.arbol_entrenado: return 0
        if self.clase_unica_arbol is not None: return self.clase_unica_arbol

        if self.bala_disparada:
            vel = float(self.velocidad_bala)
            dist = float(self.bala.x - self.jugador.x)
            alt = float(self.bala.y)
        else:
            vel = 0.0
            dist = float(self.w * 2)
            alt = float(self.ground_y)

        X = [[vel, dist, alt,
              float(self.memoria_acciones[0]),
              float(self.memoria_acciones[1]),
              float(self.memoria_acciones[2]),
              float(self.memoria_acciones[3]),
              float(self.memoria_acciones[4]),
              float(self.memoria_acciones[5]),
              float(self.memoria_acciones[6]),
              float(self.memoria_acciones[7])]]
        proba = self.arbol.predict_proba(X)[0]
        posterior = proba * self.priors_arbol
        posterior = posterior / posterior.sum()
        idx = int(np.random.choice(len(posterior), p=posterior))
        return int(self.arbol.classes_[idx])

    def _dibujar_menu(self, msg: str = "") -> None:
        self.pantalla.fill(self.NEGRO)
        txt = self.fuente.render(f"Memoria Grabada: {len(self.datos_modelo)} cuadros", True, self.BLANCO)
        self.pantalla.blit(txt, (50, 50))
        mlp_estado = "Listo" if self.modelo_entrenado else "Sin entrenar"
        arbol_estado = "Listo" if self.arbol_entrenado else "Sin entrenar"
        txt2 = self.fuente_chica.render(f"MLP: {mlp_estado}   |   Arbol: {arbol_estado}", True, self.AMARILLO)
        self.pantalla.blit(txt2, (50, 78))

        opciones = [
            "M - Jugar Manual (Inicia grabacion limpia)",
            "T - Entrenar MLP (Red Neuronal)",
            "D - Entrenar Arbol de Decision",
            "A - Auto con MLP",
            "Z - Auto con Arbol de Decision",
            "C - Exportar datos a CSV",
            "2 - Graficar 2D",
            "3 - Graficar 3D",
            "F - Fullscreen",
            "Q - Salir"
        ]
        for i, op in enumerate(opciones):
            t = self.fuente.render(op, True, self.GRIS)
            self.pantalla.blit(t, (50, 108 + i*30))

        if msg:
            m = self.fuente_chica.render(msg, True, self.AMARILLO)
            self.pantalla.blit(m, (50, 420))
        pygame.display.flip()

    def loop(self) -> None:
        reloj = pygame.time.Clock()
        msg = ""
        while self.corriendo:
            if self.en_menu:
                self._dibujar_menu(msg)
                for e in pygame.event.get():
                    if e.type == pygame.QUIT: self.corriendo = False
                    if e.type == pygame.KEYDOWN:
                        if e.key == pygame.K_m: 
                            self.modo_auto = False
                            self.en_menu = False
                            self.datos_modelo.clear()
                            self._reset_modelo()
                            self._reset_estado_juego()
                            msg = ""
                        elif e.key == pygame.K_a:
                            if self.modelo_entrenado:
                                self.modo_auto = True
                                self.usar_arbol = False
                                self.en_menu = False
                                self._reset_estado_juego()
                                msg = ""
                            else: msg = "Primero entrena el MLP (T)."
                        elif e.key == pygame.K_z:
                            if self.arbol_entrenado:
                                self.modo_auto = True
                                self.usar_arbol = True
                                self.en_menu = False
                                self._reset_estado_juego()
                                msg = ""
                            else: msg = "Primero entrena el Arbol (D)."
                        elif e.key == pygame.K_t: ok, msg = self.entrenar_modelo()
                        elif e.key == pygame.K_d: ok, msg = self.entrenar_arbol()
                        elif e.key == pygame.K_c: msg = self.exportar_datos_csv()
                        elif e.key == pygame.K_2: msg = self.graficar_datos_2d()
                        elif e.key == pygame.K_3: msg = self.graficar_datos_3d()
                        elif e.key == pygame.K_f: self._toggle_fullscreen()
                        elif e.key == pygame.K_q: self.corriendo = False
                continue 
            
            keys = pygame.key.get_pressed()
            accion_actual = 0 
            
            for e in pygame.event.get():
                if e.type == pygame.QUIT: self.corriendo = False
                if e.type == pygame.KEYDOWN and (e.key == pygame.K_ESCAPE or e.key == pygame.K_p): 
                    self.en_menu = True
                    self._reset_estado_juego()

            if self.modo_auto:
                dec = self.decision_auto_arbol() if self.usar_arbol else self.decision_auto()
                if dec == 1: self.iniciar_salto()
                self.agachado = (dec == 2)
                
                self.memoria_acciones.pop(0)
                self.memoria_acciones.append(dec)
            else:
                if keys[pygame.K_SPACE]: self.iniciar_salto(); accion_actual = 1
                elif keys[pygame.K_DOWN] or keys[pygame.K_s]: self.agachado = True; accion_actual = 2
                else: self.agachado = False

                self.registrar_datos(accion_actual)
                self.memoria_acciones.pop(0)
                self.memoria_acciones.append(accion_actual)

            self.manejar_fisica()
            if not self.bala_disparada: self.disparar_bala()
            
            self.pantalla.fill(self.NEGRO)
            
            self.fondo_x1 -= int(2 * self.scale); self.fondo_x2 -= int(2 * self.scale)
            if self.fondo_x1 <= -self.w: self.fondo_x1 = self.w
            if self.fondo_x2 <= -self.w: self.fondo_x2 = self.w
            self.pantalla.blit(self.fondo_img, (self.fondo_x1, 0))
            self.pantalla.blit(self.fondo_img, (self.fondo_x2, 0))
            
            self.pantalla.blit(self.nave_img, (self.nave.x, self.nave.y))
            
            if self.agachado and self.en_suelo: self.pantalla.blit(self.jugador_agachado_img, (self.jugador.x, self.jugador.y))
            else:
                frame = (pygame.time.get_ticks() // 100) % 8
                self.pantalla.blit(self.jugador_frames[frame], (self.jugador.x, self.jugador.y))
            
            self.bala.x += self.velocidad_bala
            bala_frame = self.bala_frames[(pygame.time.get_ticks() // 120) % 3]
            self.pantalla.blit(bala_frame, (self.bala.x, self.bala.y))
            if self.bala.x < -self.bullet_size[0]: self.bala_disparada = False
            
            if self.jugador.colliderect(self.bala): self._reset_estado_juego()
            
            pygame.display.flip()
            reloj.tick(60)

        pygame.quit()

def main() -> None:
    Juego().loop()

if __name__ == "__main__":
    main()
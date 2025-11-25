# gui_app.py  (archivo completo actualizado)
import os
import sys
import ttkbootstrap as ttk
import tkinter as tk
from ttkbootstrap.constants import *
from tkinter import filedialog, messagebox, END, Listbox, Canvas
import pandas as pd

# Import opcional de winsound (Windows)
try:
    import winsound
    WINSOUND_AVAILABLE = True
except Exception:
    WINSOUND_AVAILABLE = False

# Matplotlib embed
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from core.loader import cargar_csv
from core.validator import (
    ajustar_modelo,
    prueba_breusch_pagan,
    prueba_white,
    prueba_breusch_godfrey,
    calcular_vif,
    prueba_jarque_bera
)
from core.plots import grafico_dispersion_fig, histograma_errores_fig
from utils.helpers import format_float

PLOTS_DIR = os.path.join(os.getcwd(), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

def resource_path(relative_path):
    """Soporta PyInstaller; devuelve ruta correcta en dev o exe."""
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

def iniciar_app():
    app = ttk.Window(themename="cyborg")
    app.title("Sistema de Validación de Modelo Predicción Lineal")
    try:
        app.state("zoomed")
    except Exception:
        app.attributes("-zoomed", True)
    app.resizable(True, True)

    # ----------------- Frame carga -----------------
    frame_top = ttk.Frame(app, padding=10)
    frame_top.pack(fill="x")
    ttk.Label(frame_top, text="Archivo CSV:", font=("Ravie", 15)).grid(row=0, column=0, sticky="w")
    entrada_ruta = ttk.Entry(frame_top, width=80)
    entrada_ruta.grid(row=0, column=1, padx=8)

    def seleccionar_archivo():
        ruta = filedialog.askopenfilename(filetypes=[("CSV files","*.csv"),("All files","*.*")])
        if ruta:
            entrada_ruta.delete(0, END)
            entrada_ruta.insert(0, ruta)
            cargar_y_mostrar(ruta)

    ttk.Button(frame_top, text="Examinar", bootstyle=PRIMARY, command=seleccionar_archivo).grid(row=0, column=2)

    # ----------------- Frame selección variables -----------------
    frame_vars = ttk.Frame(app, padding=10)
    frame_vars.pack(fill="x")
    ttk.Label(frame_vars, text="Variable dependiente (Y):",font=("Bauhaus 93",14)).grid(row=0, column=0, sticky="w")
    combo_y = ttk.Combobox(frame_vars, state="readonly", width=40)
    combo_y.grid(row=0, column=1, padx=6)
    ttk.Label(frame_vars, text="Variables explicativas (X) - Ctrl+click para múltiples:",font=("Bauhaus 93",14)).grid(row=1, column=0, sticky="w", pady=(6,0))
    listbox_x = Listbox(frame_vars, selectmode="extended", width=70, height=6)
    listbox_x.grid(row=1, column=1, pady=(6,0), padx=6)

    # ----------------- Frame botones principales -----------------
    frame_buttons = ttk.Frame(app, padding=10)
    frame_buttons.pack(fill="x")
    frame_solution = ttk.Frame(app, padding=8)
    frame_solution.pack(fill="x")

    # ----------------- Frame principal: plots + resultados -----------------
    main_frame = ttk.Frame(app, padding=8)
    main_frame.pack(fill="both", expand=True)

    left_plot_frame = ttk.Frame(main_frame)
    left_plot_frame.grid(row=0, column=0, sticky="nsew", padx=(6,6), pady=6)
    center_frame = ttk.Frame(main_frame)
    center_frame.grid(row=0, column=1, sticky="nsew", padx=(6,6), pady=6)
    right_plot_frame = ttk.Frame(main_frame)
    right_plot_frame.grid(row=0, column=2, sticky="nsew", padx=(6,6), pady=6)

    main_frame.columnconfigure(0, weight=1, uniform="a")
    main_frame.columnconfigure(1, weight=2, uniform="a")
    main_frame.columnconfigure(2, weight=1, uniform="a")
    main_frame.rowconfigure(0, weight=1)

    ttk.Label(center_frame, text="Resultados:", font=("Snap ITC", 16)).pack(anchor="w")
    result_frame = Canvas(center_frame, bg="black", highlightthickness=0)
    result_frame.pack(fill="both", expand=True)
    resultados = tk.Text(result_frame, bg="black", fg="white", insertbackground="white", font=("Britannic Bold", 14), wrap="word")

    # ---------- Funciones auxiliares ----------
    def draw_octagon_border(event=None):
        result_frame.delete("all")
        w = result_frame.winfo_width()
        h = result_frame.winfo_height()
        if w < 120 or h < 80:
            result_frame.create_window(w//2, h//2, window=resultados, width=max(w-20,20), height=max(h-20,20))
            return
        m = 12
        pts = [
            m+20, m,
            w-m-20, m,
            w-m, m+20,
            w-m, h-m-20,
            w-m-20, h-m,
            m+20, h-m,
            m, h-m-20,
            m, m+20
        ]
        result_frame.create_polygon(pts, outline="#00AFFF", width=3, fill="")
        result_frame.create_window(w//2, h//2, window=resultados, width=w-50, height=h-50)

    result_frame.bind("<Configure>", draw_octagon_border)

    state = {"df": None, "last_vif": None, "variables": None, "last_resid": None, "last_fitted": None}

    def cargar_y_mostrar(ruta):
        try:
            df = cargar_csv(ruta)
            state['df'] = df
            cols = list(df.columns)
            combo_y['values'] = cols
            listbox_x.delete(0, END)
            for c in cols:
                listbox_x.insert(END, c)
            messagebox.showinfo("Archivo cargado", f"CSV cargado: {df.shape[0]} filas x {df.shape[1]} columnas.")
            clear_plots()
            resultados.delete("1.0", END)
            clear_solution_buttons()
        except Exception as e:
            messagebox.showerror("Error al cargar CSV", str(e))

    def get_selected_vars():
        if state['df'] is None:
            messagebox.showwarning("Sin datos", "Cargue primero un CSV.")
            return None, None
        y_col = combo_y.get()
        if y_col == "":
            messagebox.showwarning("Seleccionar Y", "Seleccione la variable dependiente (Y).")
            return None, None
        sel = listbox_x.curselection()
        if not sel:
            messagebox.showwarning("Seleccionar X", "Seleccione al menos una variable explicativa (X).")
            return None, None
        x_cols = [listbox_x.get(i) for i in sel]
        return y_col, x_cols

    def append_result(text):
        try:
            resultados.insert(END, text + "\n")
            resultados.see(END)
        except Exception:
            print(text)

    def clear_solution_buttons():
        for w in frame_solution.winfo_children():
            w.destroy()

    def clear_plots():
        for w in left_plot_frame.winfo_children():
            try: w.destroy()
            except: pass
        for w in right_plot_frame.winfo_children():
            try: w.destroy()
            except: pass

    # ------------- Pruebas estadísticas -------------
    def run_eficiencia_formal():
        clear_solution_buttons()
        y_col, x_cols = get_selected_vars()
        if y_col is None: return
        try:
            model, resid = ajustar_modelo(state['df'][y_col], state['df'][x_cols])
            state['last_resid'] = resid
            try: state['last_fitted'] = model.fittedvalues
            except: state['last_fitted'] = None
            bp_p = prueba_breusch_pagan(model)
            white_p = prueba_white(model)
            append_result("---- Prueba: Eficiencia formal (Heterocedasticidad) ----")
            append_result(f"Breusch-Pagan p = {format_float(bp_p)}")
            append_result(f"White p = {format_float(white_p)}")
            if bp_p > 0.05 and white_p > 0.05:
                append_result("✔ Existe una varianza constante (homocedasticidad).")
                try:
                    clear_plots()
                    fig = grafico_dispersion_fig(state['df'], y_col, x_cols, savepath=os.path.join(PLOTS_DIR, "dispersograma.png"))
                    canvas = FigureCanvasTkAgg(fig, master=left_plot_frame)
                    canvas.draw()
                    widget = canvas.get_tk_widget()
                    widget.pack(fill="both", expand=True)
                    append_result(f"> Dispersograma generado a la izquierda (guardado en plots/dispersograma.png).")
                except Exception as e:
                    append_result(f"> Error al generar dispersograma: {e}")
            else:
                append_result("✖ Heterocedasticidad detectada (varianza no constante).")
                clear_plots()
            append_result("")
        except Exception as e:
            messagebox.showerror("Error prueba eficiencia", str(e))

    def run_independencia():
        clear_solution_buttons()
        y_col, x_cols = get_selected_vars()
        if y_col is None: return
        try:
            model, resid = ajustar_modelo(state['df'][y_col], state['df'][x_cols])
            state['last_resid'] = resid
            try: state['last_fitted'] = model.fittedvalues
            except: state['last_fitted'] = None
            bg_p = prueba_breusch_godfrey(model)
            append_result("---- Prueba: Independencia de errores ----")
            append_result(f"Breusch-Godfrey p = {format_float(bg_p)}")
            if bg_p > 0.05:
                append_result("✔ Pasa la prueba de independencia (no autocorrelación).")
            else:
                append_result("✖ Autocorrelación detectada en los errores.")
            append_result("")
        except Exception as e:
            messagebox.showerror("Error prueba independencia", str(e))

    def run_colinealidad():
        clear_solution_buttons()
        y_col, x_cols = get_selected_vars()
        if y_col is None: return
        try:
            vif_series = calcular_vif(state['df'][x_cols])
            state['last_vif'] = vif_series
            max_vif = vif_series['VIF'].max()
            append_result("---- Prueba: Colinealidad (VIF) ----")
            append_result(vif_series.to_string(index=False))
            append_result(f"VIF máximo = {format_float(max_vif)}")
            if max_vif > 10:
                append_result("✖ Colinealidad severa detectada (VIF > 10).")
                crear_botones_solucion_colinealidad(vif_series, x_cols)
            elif max_vif > 5:
                append_result("⚠ Advertencia: correlación moderada (VIF entre 5 y 10).")
            else:
                append_result("✔ No se detecta colinealidad grave.")
            append_result("")
        except Exception as e:
            messagebox.showerror("Error prueba colinealidad", str(e))

    # ---------------- Funciones solución colinealidad ----------------
    def crear_botones_solucion_colinealidad(vif_series, x_cols):
        clear_solution_buttons()
        ttk.Label(frame_solution, text="Soluciones sugeridas:", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, padx=6)

        def solucion_eliminar():
            var_to_drop = vif_series.sort_values("VIF", ascending=False).iloc[0]['variable']
            confirm = messagebox.askyesno("Eliminar variable", f"Desea eliminar la variable '{var_to_drop}' del conjunto X?")
            if not confirm: return
            _drop_variable_from_state(var_to_drop)
            append_result(f"> Acción: Eliminada variable '{var_to_drop}'. Recalcule la prueba si desea.")
            clear_solution_buttons()

        btn_eliminar = ttk.Button(frame_solution, text="Eliminar variable (drop)", bootstyle=WARNING, command=solucion_eliminar)
        btn_eliminar.grid(row=0, column=1, padx=6)

        def solucion_combinar():
            top = vif_series.sort_values("VIF", ascending=False).head(2)['variable'].tolist()
            if len(top) < 2:
                messagebox.showinfo("Combinar", "No hay suficientes variables para combinar.")
                return
            new_name = f"{top[0]}_AVG_{top[1]}"
            state['df'][new_name] = (state['df'][top[0]] + state['df'][top[1]]) / 2.0
            _drop_variable_from_state(top[0], update_message=False)
            _drop_variable_from_state(top[1], update_message=False)
            listbox_x.insert(END, new_name)
            append_result(f"> Acción: Combinadas '{top[0]}' y '{top[1]}' en '{new_name}'. Recalcule la prueba si desea.")
            clear_solution_buttons()

        btn_combinar = ttk.Button(frame_solution, text="Combinar variables (avg)", bootstyle=INFO, command=solucion_combinar)
        btn_combinar.grid(row=0, column=2, padx=6)

        def solucion_ridge():
            try:
                from sklearn.linear_model import Ridge
            except Exception:
                messagebox.showerror("sklearn requerido", "Para usar Ridge instale scikit-learn: pip install scikit-learn")
                return
            y_col_sel, x_cols_sel = get_selected_vars()
            X = state['df'][x_cols_sel].astype(float).values
            y = state['df'][y_col_sel].astype(float).values
            ridge = Ridge(alpha=1.0)
            ridge.fit(X, y)
            coefs = ridge.coef_
            msg = "Coeficientes (Ridge alpha=1.0):\n"
            for name, c in zip(x_cols_sel, coefs):
                msg += f"  {name}: {format_float(c)}\n"
            append_result("> Acción: Ajuste Ridge realizado (ver coeficientes).")
            append_result(msg)
            clear_solution_buttons()

        btn_ridge = ttk.Button(frame_solution, text="Regularizar (Ridge)", bootstyle=SUCCESS, command=solucion_ridge)
        btn_ridge.grid(row=0, column=3, padx=6)

    def _drop_variable_from_state(varname, update_message=True):
        try: state['df'].drop(columns=[varname], inplace=True)
        except: pass
        try:
            items = listbox_x.get(0, END)
            if varname in items:
                idx = items.index(varname)
                listbox_x.delete(idx)
        except: pass
        if update_message:
            append_result(f"> Eliminada variable '{varname}' del conjunto X.")

    # ------------- Prueba normalidad -------------
    def run_normalidad():
        clear_solution_buttons()
        y_col, x_cols = get_selected_vars()
        if y_col is None: return
        try:
            model, resid = ajustar_modelo(state['df'][y_col], state['df'][x_cols])
            state['last_resid'] = resid
            jb_stat, jb_p = prueba_jarque_bera(resid)
            append_result("---- Prueba: Normalidad de errores ----")
            append_result(f"Jarque-Bera stat = {format_float(jb_stat)}, p = {format_float(jb_p)}")
            if jb_p > 0.05:
                append_result("✔ Los errores no rechazan normalidad (aprox normal).")
            else:
                append_result("✖ Los errores NO siguen distribución normal (rechazada).")
            append_result("")
            try:
                fig = histograma_errores_fig(resid, savepath=os.path.join(PLOTS_DIR, "hist_residuos.png"))
                for w in right_plot_frame.winfo_children():
                    try: w.destroy()
                    except: pass
                canvas = FigureCanvasTkAgg(fig, master=right_plot_frame)
                canvas.draw()
                widget = canvas.get_tk_widget()
                widget.pack(fill="both", expand=True)
                append_result(f"> Histograma generado a la derecha (guardado en plots/hist_residuos.png).")
            except Exception as e:
                append_result(f"> Error al generar histograma: {e}")
        except Exception as e:
            messagebox.showerror("Error prueba normalidad", str(e))

    # ---------------- Sonidos hover/click ----------------
    def play_sound(event_type="hover"):
        try:
            if not WINSOUND_AVAILABLE: return
            path = resource_path("sounds/hover.wav") if event_type=="hover" else resource_path("sounds/click.wav")
            if os.path.exists(path):
                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        except: pass

    def stop_sound():
        try:
            if WINSOUND_AVAILABLE:
                winsound.PlaySound(None, winsound.SND_PURGE)
        except: pass

    # ---------------- Botones octagonales ----------------
    def create_octagon_button(parent, text, command, color="#00FFFF", hover_outline="#FFD700", width=140, height=60):
        cont = ttk.Frame(parent)
        cont.pack(side="left", padx=8)
        canvas = tk.Canvas(cont, width=width, height=height, bg="black", highlightthickness=0)
        canvas.pack()
        padx, pady = 10,6
        left, right = padx, width-padx
        top, bottom = pady, height-pady
        pts = [
            left+12, top, right-12, top, right, top+12, right, bottom-12,
            right-12, bottom, left+12, bottom, left, bottom-12, left, top+12
        ]
        poly = canvas.create_polygon(pts, outline=color, fill="", width=3)
        txt = canvas.create_text(width//2, height//2, text=text, fill="white",font=("Gill Sans Ultra Bold Condensed",11))
        press_shift, pressed, hover_active = 3, {"down":False}, {"on":False}
        def on_enter(e): 
            canvas.itemconfig(poly, outline=hover_outline); 
            if not hover_active["on"]: 
                hover_active["on"]=True; 
                play_sound("hover")
        def on_leave(e): 
            canvas.itemconfig(poly, outline=color); 
            hover_active["on"]=False; 
            stop_sound()
            if pressed["down"]:
                canvas.move(poly, 0, -press_shift)
                canvas.move(txt, 0, -press_shift)
                pressed["down"] = False
        def on_press(e): 
            play_sound("click"); 
            if not pressed["down"]: 
                canvas.move(poly,0,press_shift); 
                canvas.move(txt,0,press_shift); 
                pressed["down"]=True
        def on_release(e):
            if pressed["down"]: 
                canvas.move(poly,0,-press_shift); 
                canvas.move(txt,0,-press_shift); 
                pressed["down"]=False
            try: 
                command()
            except Exception as ex: 
                messagebox.showerror("Error", str(ex))
        for item in (poly, txt):
            canvas.tag_bind(item,"<Enter>",on_enter)
            canvas.tag_bind(item,"<Leave>",on_leave)
            canvas.tag_bind(item,"<ButtonPress-1>",on_press)
            canvas.tag_bind(item,"<ButtonRelease-1>",on_release)
        return canvas

    # ---------------- Cierre seguro con os._exit(0) ----------------
    def quit_app():
        try: stop_sound()
        except: pass
        try: app.quit()
        except: pass
        try: app.destroy()
        except: pass
        os._exit(0)

    # --- Botones principales octagonales ---
    colors = ["#00FFFF","#00FF00","#FF00FF","#FF4500","#FF4040"]
    create_octagon_button(frame_buttons, "Eficiencia formal", run_eficiencia_formal, color=colors[0])
    create_octagon_button(frame_buttons, "Independencia", run_independencia, color=colors[1])
    create_octagon_button(frame_buttons, "Colinealidad", run_colinealidad, color=colors[2])
    create_octagon_button(frame_buttons, "Normalidad", run_normalidad, color=colors[3])
    create_octagon_button(frame_buttons, "⏻ Salir", quit_app, color=colors[4])

    app.protocol("WM_DELETE_WINDOW", quit_app)
    app.mainloop()

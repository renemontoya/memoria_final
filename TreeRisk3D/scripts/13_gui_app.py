import os
import sys
import threading
import subprocess
from pathlib import Path
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image

# Configuración de apariencia
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Ventana principal
        self.title("TreeRisk3D - Consolidación Tesis")
        self.geometry("1100x700")

        # Configurar grid (1 fila, 2 columnas)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Variables
        self.selected_input_path = None
        self.process = None

        # --- Sidebar ---
        self.sidebar_frame = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(6, weight=1)

        logo_path = Path(__file__).resolve().parents[1] / "assets" / "tree_logo.png"
        if logo_path.exists():
            pil_logo = Image.open(logo_path)
            self.logo_image = ctk.CTkImage(light_image=pil_logo, dark_image=pil_logo, size=(40, 40))
            self.logo_label = ctk.CTkLabel(self.sidebar_frame, text=" TreeRisk3D", image=self.logo_image, compound="left", font=ctk.CTkFont(size=22, weight="bold"))
        else:
            self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="TreeRisk3D", font=ctk.CTkFont(size=24, weight="bold"))
        
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 20))

        # 1. Selección de Archivo/Carpeta
        self.btn_select = ctk.CTkButton(self.sidebar_frame, text="📁 Seleccionar Video o Carpeta", command=self.select_input, fg_color="#17a2b8", hover_color="#138496")
        self.btn_select.grid(row=1, column=0, padx=20, pady=10)

        self.input_label = ctk.CTkLabel(self.sidebar_frame, text="Ninguna entrada seleccionada", text_color="gray", wraplength=240)
        self.input_label.grid(row=2, column=0, padx=20, pady=(0, 20))

        # 2. Cantidad de Frames para Prueba
        self.frames_label = ctk.CTkLabel(self.sidebar_frame, text="Frames para Prueba (Test):", anchor="w", font=ctk.CTkFont(weight="bold"))
        self.frames_label.grid(row=3, column=0, padx=20, pady=(10, 0), sticky="w")
        
        self.frames_entry = ctk.CTkEntry(self.sidebar_frame, placeholder_text="Ej. 100")
        self.frames_entry.insert(0, "100")
        self.frames_entry.grid(row=4, column=0, padx=20, pady=(5, 30), sticky="ew")

        # 3. Botón de Iniciar Pipeline Maestro
        self.btn_run_gt = ctk.CTkButton(self.sidebar_frame, text="🌟 GENERAR GROUND TRUTH", fg_color="#ffc107", hover_color="#e0a800", text_color="black", command=self.run_gt_pipeline, state="disabled")
        self.btn_run_gt.grid(row=5, column=0, padx=20, pady=(10, 10))

        self.btn_run = ctk.CTkButton(self.sidebar_frame, text="🚀 INICIAR PIPELINE FINAL", fg_color="#28a745", hover_color="#218838", command=self.run_pipeline, state="disabled")
        self.btn_run.grid(row=6, column=0, padx=20, pady=(10, 20))

        # 4. Herramientas Extra
        self.btn_compare = ctk.CTkButton(self.sidebar_frame, text="👀 COMPARAR MODELOS", fg_color="#6f42c1", hover_color="#59339d", command=self.run_compare, state="disabled")
        self.btn_compare.grid(row=7, column=0, padx=20, pady=(10, 10))

        self.btn_eval_dust3r = ctk.CTkButton(self.sidebar_frame, text="📊 EVALUAR SOLO DUST3R (100)", fg_color="#fd7e14", hover_color="#e36a0d", command=self.run_eval_dust3r, state="disabled")
        self.btn_eval_dust3r.grid(row=8, column=0, padx=20, pady=(10, 20))

        # --- Main View ---
        self.main_frame = ctk.CTkFrame(self, corner_radius=10)
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)

        self.console_label = ctk.CTkLabel(self.main_frame, text="Consola de Ejecución", font=ctk.CTkFont(size=16, weight="bold"))
        self.console_label.grid(row=0, column=0, padx=20, pady=(10, 0), sticky="w")

        self.console_textbox = ctk.CTkTextbox(self.main_frame, font=ctk.CTkFont(family="Consolas", size=12), wrap="word")
        self.console_textbox.grid(row=1, column=0, padx=20, pady=10, sticky="nsew")
        self.console_textbox.insert("0.0", "Bienvenido a TreeRisk3D (Edición Tesis).\nSelecciona un video o carpeta de fotos para comenzar la extracción, segmentación y reconstrucción multimodelo.\n")
        self.console_textbox.configure(state="disabled")

        self.status_label = ctk.CTkLabel(self.main_frame, text="Estado: Esperando...", text_color="yellow")
        self.status_label.grid(row=2, column=0, padx=20, pady=(0, 10), sticky="w")

    def select_input(self):
        # Preguntar si quiere carpeta o archivo
        choice = messagebox.askquestion("Tipo de Entrada", "¿Deseas seleccionar un Video (SÍ) o una Carpeta con Fotos (NO)?", icon='question')
        
        initial_dir = Path(__file__).resolve().parents[1] / "data" / "arbocensus" / "trees"
        if not initial_dir.exists():
            initial_dir = Path.home()

        if choice == 'yes':
            path = filedialog.askopenfilename(initialdir=str(initial_dir), title="Selecciona el Video", filetypes=[("Videos", "*.mp4 *.mov *.avi *.mkv")])
        else:
            path = filedialog.askdirectory(initialdir=str(initial_dir), title="Selecciona la Carpeta con Fotos")

        if path:
            self.selected_input_path = Path(path)
            self.input_label.configure(text=f"Entrada: {self.selected_input_path.name}", text_color="white")
            self.btn_run.configure(state="normal")
            self.btn_run_gt.configure(state="normal")
            self.btn_compare.configure(state="normal")
            self.btn_eval_dust3r.configure(state="normal")
            self.write_console(f"\nEntrada seleccionada: {self.selected_input_path}\n")

    def write_console(self, text):
        self.console_textbox.configure(state="normal")
        self.console_textbox.insert("end", text)
        self.console_textbox.see("end")
        self.console_textbox.configure(state="disabled")
        
    def set_status(self, text, color="yellow"):
        self.status_label.configure(text=f"Estado: {text}", text_color=color)

    def run_pipeline(self):
        if not self.selected_input_path:
            return

        try:
            frames_count = int(self.frames_entry.get())
            if frames_count <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "La cantidad de frames debe ser un número entero positivo.")
            return

        self.btn_run.configure(state="disabled", text="EJECUTANDO...")
        self.btn_select.configure(state="disabled")
        self.frames_entry.configure(state="disabled")
        
        self.console_textbox.configure(state="normal")
        self.console_textbox.delete("0.0", "end")
        self.console_textbox.configure(state="disabled")

        self.set_status("Iniciando Pipeline Maestro...", "cyan")

        threading.Thread(target=self._run_process, args=(frames_count,), daemon=True).start()

    def run_compare(self):
        if not self.selected_input_path:
            return
        out_dir = self.selected_input_path.parent / f"thesis_results_{self.selected_input_path.stem}"
        if not out_dir.exists():
            messagebox.showerror("Error", "Aún no se han generado resultados.")
            return
        
        script_path = Path(__file__).resolve().parent / "19_view_models_side_by_side.py"
        base_python = sys.executable
        dust3r_python = str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe")
        python_exe = dust3r_python if Path(dust3r_python).exists() else base_python
        
        self.write_console("\nAbriendo comparador de modelos...\n")
        subprocess.Popen([python_exe, str(script_path), "--out_dir", str(out_dir)])

    def run_eval_dust3r(self):
        if not self.selected_input_path:
            return
        frames_count = self.frames_entry.get()
        out_dir = self.selected_input_path.parent / f"thesis_results_{self.selected_input_path.stem}"
        
        script_path = Path(__file__).resolve().parent / "20_eval_dust3r_100.py"
        base_python = sys.executable
        dust3r_python = str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe")
        python_exe = dust3r_python if Path(dust3r_python).exists() else base_python
        
        self.write_console(f"\nEjecutando evaluación aislada DUSt3R ({frames_count} imágenes) vs GT...\n")
        threading.Thread(target=self._run_eval_dust3r_thread, args=(python_exe, script_path, out_dir, frames_count), daemon=True).start()

    def _run_eval_dust3r_thread(self, python_exe, script_path, out_dir, frames):
        try:
            process = subprocess.Popen(
                [python_exe, str(script_path), "--out_dir", str(out_dir), "--frames", str(frames)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='replace'
            )
            for line in iter(process.stdout.readline, ''):
                self.after(0, self.write_console, line)
            process.stdout.close()
            process.wait()
            self.after(0, self.set_status, "Evaluación DUSt3R completada.", "green")
        except Exception as e:
            self.after(0, self.set_status, "Error en Evaluación", "red")
            self.after(0, self.write_console, f"\n[ERROR] {e}\n")

    def run_gt_pipeline(self):
        if not self.selected_input_path:
            return

        out_dir = self.selected_input_path.parent / f"thesis_results_{self.selected_input_path.stem}"
        seg_dir = out_dir / "02_segmented_frames"
        force_reextract = False
        if seg_dir.exists() and len(list(seg_dir.glob("*.*"))) > 0:
            choice = messagebox.askyesno(
                "Segmentación Encontrada",
                "Ya existen imágenes extraídas y segmentadas.\n\n¿Deseas BORRAR todo y realizar la extracción y segmentación de nuevo desde cero?\n\n(Sí = Borrar y Re-extraer | No = Usar las existentes)"
            )
            if choice:
                force_reextract = True

        self.btn_run.configure(state="disabled")
        self.btn_run_gt.configure(state="disabled", text="GENERANDO GT...")
        self.btn_select.configure(state="disabled")
        self.frames_entry.configure(state="disabled")
        
        self.console_textbox.configure(state="normal")
        self.console_textbox.delete("0.0", "end")
        self.console_textbox.configure(state="disabled")

        self.set_status("Iniciando Ground Truth Interactivo...", "cyan")

        threading.Thread(target=self._run_gt_process, args=(force_reextract,), daemon=True).start()

    def _run_gt_process(self, force_reextract):
        script_path = Path(__file__).with_name("18_run_ground_truth_pipeline.py")
        out_dir = self.selected_input_path.parent / f"thesis_results_{self.selected_input_path.stem}"
        
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--input_path", str(self.selected_input_path),
            "--out_dir", str(out_dir)
        ]
        
        if force_reextract:
            cmd.append("--force_reextract")

        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE,
                text=True,
                bufsize=1,
                universal_newlines=True
            )

            for line in self.process.stdout:
                self.after(0, self.write_console, line)
                
                if "[PAUSE_FOR_VERIFICATION]" in line:
                    seg_dir = line.split("[PAUSE_FOR_VERIFICATION]")[-1].strip()
                    self.after(0, self.show_segmentation_popup, seg_dir)

            self.process.wait()
            
            if self.process.returncode == 0:
                self.after(0, self.set_status, "GT Completado exitosamente.", "#28a745")
                self.after(0, self.write_console, "\n[Ground Truth finalizado correctamente]\n")
            else:
                self.after(0, self.set_status, "Error en la ejecución de GT.", "red")
                self.after(0, self.write_console, f"\n[El proceso terminó con error: {self.process.returncode}]\n")

        except Exception as e:
            self.after(0, self.write_console, f"\n[Error interno: {str(e)}]\n")
            self.after(0, self.set_status, "Fallo interno", "red")

        finally:
            self.after(0, self.reset_buttons)

    def _run_process(self, test_frames):
        script_path = Path(__file__).with_name("16_master_pipeline.py")
        
        out_dir = self.selected_input_path.parent / f"thesis_results_{self.selected_input_path.stem}"
        
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--input_path", str(self.selected_input_path),
            "--out_dir", str(out_dir),
            "--test_frames", str(test_frames)
        ]

        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE,
                text=True,
                bufsize=1,
                universal_newlines=True
            )

            for line in self.process.stdout:
                self.after(0, self.write_console, line)
                
                # Detectar la pausa de segmentación
                if "[PAUSE_FOR_VERIFICATION]" in line:
                    seg_dir = line.split("[PAUSE_FOR_VERIFICATION]")[-1].strip()
                    self.after(0, self.show_segmentation_popup, seg_dir)

            self.process.wait()
            
            if self.process.returncode == 0:
                self.after(0, self.set_status, "Completado exitosamente.", "#28a745")
                self.after(0, self.write_console, "\n[Pipeline finalizado correctamente]\n")
            else:
                self.after(0, self.set_status, "Error en la ejecución.", "red")
                self.after(0, self.write_console, f"\n[El proceso terminó con error: {self.process.returncode}]\n")

        except Exception as e:
            self.after(0, self.write_console, f"\n[Error interno: {str(e)}]\n")
            self.after(0, self.set_status, "Fallo interno", "red")

        finally:
            self.after(0, self.reset_buttons)

    def reset_buttons(self):
        self.btn_run.configure(state="normal", text="🚀 INICIAR PIPELINE FINAL")
        self.btn_run_gt.configure(state="normal", text="🌟 GENERAR GROUND TRUTH")
        self.btn_select.configure(state="normal")
        self.frames_entry.configure(state="normal")

    def show_segmentation_popup(self, segmented_dir):
        self.set_status("Esperando revisión de segmentación...", "orange")
        self.write_console("\n!!! SISTEMA PAUSADO !!!\nPor favor revisa la carpeta y elimina las fotos malas.\n")
        
        # Abrir el explorador de archivos en la carpeta
        if os.name == 'nt':
            os.startfile(segmented_dir)

        popup = ctk.CTkToplevel(self)
        popup.title("Revisión Manual")
        popup.geometry("400x200")
        popup.attributes("-topmost", True)
        
        lbl = ctk.CTkLabel(popup, text="Se ha abierto la carpeta con las imágenes segmentadas.\n\nPor favor, revisa y ELIMINA las imágenes que:\n- Hayan enfocado otro árbol\n- Hayan salido borrosas o malas", wraplength=350)
        lbl.pack(pady=20, padx=20)

        def on_continue():
            popup.destroy()
            self.set_status("Reanudando ejecución...", "cyan")
            self.write_console("Continuando con la generación de los 6 modelos...\n")
            if self.process and self.process.stdin:
                try:
                    self.process.stdin.write("\n")
                    self.process.stdin.flush()
                except Exception as e:
                    self.write_console(f"Error reanudando proceso: {e}\n")

        btn = ctk.CTkButton(popup, text="Listo, Continuar Reconstrucción", command=on_continue, fg_color="#28a745", hover_color="#218838")
        btn.pack(pady=10)

if __name__ == "__main__":
    app = App()
    app.mainloop()

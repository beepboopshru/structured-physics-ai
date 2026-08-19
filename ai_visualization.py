# PhysAIcs - AI Visualization Module
# Enhanced visualization tools for AI video generation

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec
from typing import Dict, List, Any, Optional, Tuple
import os
import time
from PIL import Image
import io

class AIVisualizer:
    """Enhanced visualization tools for physics simulations optimized for AI video generation"""
    
    def __init__(self, figsize=(12, 8), dpi=150, output_dir="visualization_output"):
        self.figsize = figsize
        self.dpi = dpi
        self.current_figure = None
        self.current_axes = None
        self.current_animation = None
        self.output_dir = output_dir
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Custom color maps for visualizations
        self.color_maps = {
            "energy": plt.cm.viridis,
            "velocity": plt.cm.plasma,
            "trajectory": plt.cm.cool,
            "discovery": LinearSegmentedColormap.from_list("discovery", ["#2E86C1", "#F1C40F", "#E74C3C"])
        }
    
    def animate_pendulum(self, lengths: List[float], angles: List[float], periods: List[float], 
                        duration: float = 5.0, fps: int = 30, title: str = "Pendulum Motion",
                        save_path: Optional[str] = None) -> animation.FuncAnimation:
        """Create a visually rich animation of pendulum motion for multiple pendulums
        
        Args:
            lengths: List of pendulum lengths in meters
            angles: List of initial angles in radians
            periods: List of pendulum periods in seconds
            duration: Total animation duration in seconds
            fps: Frames per second
            title: Animation title
            save_path: Path to save the animation (if None, not saved)
            
        Returns:
            Animation object
        """
        # Create figure with dark background for better visual appeal
        fig = plt.figure(figsize=self.figsize, dpi=self.dpi, facecolor='#1E1E1E')
        ax = fig.add_subplot(111, facecolor='#1E1E1E')
        
        # Set up pendulum visualization parameters
        num_pendulums = len(lengths)
        colors = plt.cm.rainbow(np.linspace(0, 1, num_pendulums))
        
        # Calculate time steps
        total_frames = int(duration * fps)
        dt = duration / total_frames
        time_points = np.linspace(0, duration, total_frames)
        
        # Set up pendulum objects
        pendulums = []
        trails = []
        bob_positions = []
        
        for i in range(num_pendulums):
            # Create pendulum line (rod)
            line, = ax.plot([], [], '-', lw=2, color=colors[i], alpha=0.8)
            
            # Create pendulum bob (mass)
            bob_size = 15 + 10 * (lengths[i] / max(lengths))  # Size based on length
            bob, = ax.plot([], [], 'o', ms=bob_size, color=colors[i])
            
            # Create trail for pendulum path
            trail, = ax.plot([], [], '-', lw=1, color=colors[i], alpha=0.3)
            
            # Store objects
            pendulums.append((line, bob))
            trails.append(trail)
            bob_positions.append([])
            
        # Set up time display with custom styling
        time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='white', 
                           fontsize=12, bbox=dict(facecolor='black', alpha=0.5))
        
        # Set up pendulum info display
        info_text = []
        for i in range(num_pendulums):
            text = ax.text(0.02, 0.90 - i*0.05, '', transform=ax.transAxes, 
                          color=colors[i], fontsize=10, 
                          bbox=dict(facecolor='black', alpha=0.5))
            info_text.append(text)
        
        # Set axis limits with some padding
        max_length = max(lengths) * 1.2
        ax.set_xlim(-max_length, max_length)
        ax.set_ylim(-max_length, max_length * 0.2)
        
        # Set labels and title with custom styling
        ax.set_title(title, color='white', fontsize=16)
        ax.set_xlabel('Position (m)', color='white')
        ax.set_ylabel('Position (m)', color='white')
        
        # Style the plot for better visual appeal
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.set_facecolor('#1E1E1E')
        ax.spines['bottom'].set_color('white')
        ax.spines['top'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['right'].set_color('white')
        ax.tick_params(colors='white')
        
        # Equal aspect ratio for spatial dimensions
        ax.set_aspect('equal')
        
        # Animation initialization function
        def init():
            for line, bob in pendulums:
                line.set_data([], [])
                bob.set_data([], [])
            for trail in trails:
                trail.set_data([], [])
            time_text.set_text('')
            for text in info_text:
                text.set_text('')
            return [line for line, _ in pendulums] + [bob for _, bob in pendulums] + trails + [time_text] + info_text
        
        # Animation function
        def animate(frame):
            t = time_points[frame]
            
            for i, ((line, bob), trail) in enumerate(zip(pendulums, trails)):
                # Calculate pendulum position
                length = lengths[i]
                angle = angles[i] * np.cos(2 * np.pi * t / periods[i])
                
                # Calculate bob position
                x = length * np.sin(angle)
                y = -length * np.cos(angle)
                
                # Update pendulum rod
                line.set_data([0, x], [0, y])
                
                # Update pendulum bob
                bob.set_data([x], [y])  # Wrap x and y in lists to make them sequences
                
                # Update trail
                bob_positions[i].append((x, y))
                # Keep only the last 50 positions for the trail
                if len(bob_positions[i]) > 50:
                    bob_positions[i] = bob_positions[i][-50:]
                
                trail_x, trail_y = zip(*bob_positions[i]) if bob_positions[i] else ([], [])
                trail.set_data(trail_x, trail_y)
                
                # Update info text
                info_text[i].set_text(f"L={lengths[i]:.2f}m, θ₀={angles[i]:.2f}rad, T={periods[i]:.2f}s")
            
            # Update time text
            time_text.set_text(f'Time: {t:.2f}s')
            
            return [line for line, _ in pendulums] + [bob for _, bob in pendulums] + trails + [time_text] + info_text
        
        # Create animation
        anim = FuncAnimation(fig, animate, frames=total_frames,
                             init_func=init, blit=True, interval=1000/fps)
        
        # Save animation if path provided
        if save_path:
            try:
                # Try to use FFMpegWriter first
                writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist='PhysAIcs'), 
                                               bitrate=5000)
                anim.save(save_path, writer=writer)
                print(f"Animation saved to {save_path}")
            except FileNotFoundError:
                # FFmpeg not found, use fallback method
                print("FFmpeg not found. Saving individual frames instead...")
                # Create a directory for frames based on the save_path
                frames_dir = save_path.replace('.mp4', '_frames')
                if not os.path.exists(frames_dir):
                    os.makedirs(frames_dir)
                
                # Save frames using the save_animation_frames method
                self.save_animation_frames(
                    animation_obj=anim,
                    output_dir=frames_dir,
                    prefix="frame",
                    format="png"
                )
                print(f"Animation frames saved to {frames_dir}")
                
                # Try to use PillowWriter as a fallback for video
                try:
                    pillow_path = save_path.replace('.mp4', '.gif')
                    pillow_writer = animation.PillowWriter(fps=fps//2)  # Lower fps for GIF
                    anim.save(pillow_path, writer=pillow_writer)
                    print(f"Animation saved as GIF to {pillow_path}")
                except Exception as e:
                    print(f"Could not create GIF: {e}")
                    print("Please use the saved frames for video creation.")
        
        # Store current figure and animation
        self.current_figure = fig
        self.current_animation = anim
        
        return anim
    
    def visualize_pendulum_discovery(self, experimental_data: List[Dict], 
                                    discovered_laws: List[Dict],
                                    save_path: Optional[str] = None) -> plt.Figure:
        """Create a visually rich visualization of pendulum discovery process
        
        Args:
            experimental_data: List of experimental data points
            discovered_laws: List of discovered laws
            save_path: Path to save the visualization
            
        Returns:
            Figure object
        """
        # Create figure with dark background
        fig = plt.figure(figsize=self.figsize, dpi=self.dpi, facecolor='#1E1E1E')
        gs = gridspec.GridSpec(2, 2, height_ratios=[2, 1])
        
        # Extract data
        lengths = [point["length"] for point in experimental_data]
        periods = [point["measured_period"] for point in experimental_data]
        angles = [point["initial_angle"] for point in experimental_data]
        
        # Plot 1: Period vs Length with angle as color
        ax1 = fig.add_subplot(gs[0, 0], facecolor='#1E1E1E')
        scatter = ax1.scatter(lengths, periods, c=angles, cmap=self.color_maps["discovery"], 
                             s=80, alpha=0.8, edgecolor='white')
        
        # Add theoretical curves
        L_range = np.linspace(min(lengths)*0.9, max(lengths)*1.1, 100)
        g = 9.81  # m/s²
        
        # Simple pendulum formula
        T_simple = 2 * np.pi * np.sqrt(L_range / g)
        ax1.plot(L_range, T_simple, '--', color='#3498DB', 
                label='T = 2π√(L/g)', linewidth=2)
        
        # Angle-corrected formula for a medium angle
        medium_angle = np.mean(angles)
        angle_correction = 1 + (1/16) * np.sin(medium_angle/2)**2
        T_corrected = T_simple * angle_correction
        ax1.plot(L_range, T_corrected, '-', color='#E74C3C',
                label=f'With angle correction (θ={medium_angle:.2f})', linewidth=2)
        
        # Style the plot
        ax1.set_xlabel('Pendulum Length (m)', color='white', fontsize=12)
        ax1.set_ylabel('Period (s)', color='white', fontsize=12)
        ax1.set_title('Pendulum Period vs Length', color='white', fontsize=14)
        ax1.grid(True, linestyle='--', alpha=0.3)
        ax1.tick_params(colors='white')
        for spine in ax1.spines.values():
            spine.set_color('white')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax1)
        cbar.set_label('Initial Angle (rad)', color='white')
        cbar.ax.yaxis.set_tick_params(color='white')
        cbar.outline.set_edgecolor('white')
        plt.setp(plt.getp(cbar.ax, 'yticklabels'), color='white')
        
        # Add legend with custom styling
        legend = ax1.legend(loc='upper left', facecolor='#1E1E1E', edgecolor='white')
        for text in legend.get_texts():
            text.set_color('white')
        
        # Plot 2: 3D visualization of pendulum parameters
        ax2 = fig.add_subplot(gs[0, 1], projection='3d', facecolor='#1E1E1E')
        ax2.scatter(lengths, angles, periods, c=periods, cmap=self.color_maps["energy"], 
                   s=50, alpha=0.8, edgecolor='white')
        
        # Style the 3D plot
        ax2.set_xlabel('Length (m)', color='white')
        ax2.set_ylabel('Angle (rad)', color='white')
        ax2.set_zlabel('Period (s)', color='white')
        ax2.set_title('Pendulum Parameter Space', color='white', fontsize=14)
        ax2.tick_params(colors='white')
        ax2.xaxis.pane.fill = False
        ax2.yaxis.pane.fill = False
        ax2.zaxis.pane.fill = False
        ax2.xaxis.pane.set_edgecolor('white')
        ax2.yaxis.pane.set_edgecolor('white')
        ax2.zaxis.pane.set_edgecolor('white')
        ax2.grid(True, linestyle='--', alpha=0.3)
        
        # Plot 3: Discovered laws accuracy
        ax3 = fig.add_subplot(gs[1, :], facecolor='#1E1E1E')
        
        if discovered_laws:
            names = [law["name"] for law in discovered_laws]
            accuracies = [law["accuracy"] for law in discovered_laws]
            
            # Create gradient colors based on accuracy
            colors = self.color_maps["discovery"](np.array(accuracies))
            
            # Create bar chart with custom styling
            bars = ax3.bar(names, accuracies, color=colors, edgecolor='white', alpha=0.8)
            
            # Add accuracy values on top of bars
            for bar, accuracy in zip(bars, accuracies):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                       f'{accuracy:.2f}', ha='center', va='bottom', color='white')
            
            # Add horizontal lines for accuracy thresholds
            ax3.axhline(y=0.9, color='#2ECC71', linestyle='--', alpha=0.8, 
                       label='Excellent Accuracy')
            ax3.axhline(y=0.8, color='#F1C40F', linestyle='--', alpha=0.8,
                       label='Good Accuracy')
            ax3.axhline(y=0.7, color='#E74C3C', linestyle='--', alpha=0.8,
                       label='Fair Accuracy')
            
            # Add legend
            legend = ax3.legend(loc='upper right', facecolor='#1E1E1E', edgecolor='white')
            for text in legend.get_texts():
                text.set_color('white')
        else:
            ax3.text(0.5, 0.5, 'No laws discovered yet', 
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax3.transAxes, color='white', fontsize=14)
        
        # Style the plot
        ax3.set_xlabel('Physics Law', color='white', fontsize=12)
        ax3.set_ylabel('Accuracy', color='white', fontsize=12)
        ax3.set_title('Discovered Pendulum Laws', color='white', fontsize=14)
        ax3.set_ylim(0, 1.1)
        ax3.grid(True, axis='y', linestyle='--', alpha=0.3)
        ax3.tick_params(colors='white')
        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right', color='white')
        for spine in ax3.spines.values():
            spine.set_color('white')
        
        # Adjust layout
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path:
            fig.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor='none', dpi=self.dpi)
            print(f"Visualization saved to {save_path}")
        
        # Store current figure
        self.current_figure = fig
        
        return fig
    
    def save_animation_frames(self, animation_obj: animation.FuncAnimation, 
                             output_dir: Optional[str] = None, 
                             prefix: str = "frame", format: str = "png") -> str:
        """Save animation frames as individual image files for AI video generation
        
        Args:
            animation_obj: Animation object to save
            output_dir: Directory to save frames (if None, uses self.output_dir)
            prefix: Filename prefix for frames
            format: Image format (png, jpg, etc.)
            
        Returns:
            Path to the output directory
        """
        if output_dir is None:
            output_dir = os.path.join(self.output_dir, f"{prefix}_{int(time.time())}")
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        print(f"Saving animation frames to {output_dir}...")
        
        # Get figure from animation
        fig = animation_obj._fig
        
        # Get the animation's frame sequence and animate function
        frame_seq = animation_obj.new_frame_seq()
        animate_func = animation_obj._func
        
        # Save each frame
        frame_count = 0
        for frame_num in frame_seq:
            # Draw the frame using the animation's animate function
            animate_func(frame_num)
            
            # Save the frame
            frame_path = os.path.join(output_dir, f"{prefix}_{frame_count:04d}.{format}")
            fig.savefig(frame_path, facecolor=fig.get_facecolor(), 
                      edgecolor='none', dpi=self.dpi)
            frame_count += 1
        
        print(f"Saved {frame_count} frames to {output_dir}")
        return output_dir
    
    def create_discovery_timeline(self, meta_history: List[Dict], 
                                save_path: Optional[str] = None) -> plt.Figure:
        """Create a visually rich timeline of the discovery process
        
        Args:
            meta_history: List of metacognitive states during discovery
            save_path: Path to save the visualization
            
        Returns:
            Figure object
        """
        # Create figure with dark background
        fig = plt.figure(figsize=self.figsize, dpi=self.dpi, facecolor='#1E1E1E')
        gs = gridspec.GridSpec(2, 1, height_ratios=[2, 1])
        
        # Extract data
        iterations = [entry.get("iteration", i+1) for i, entry in enumerate(meta_history)]
        self_awareness = [entry.get("self_awareness", 0) for entry in meta_history]
        confidence = [entry.get("confidence", 0) for entry in meta_history]
        curiosity = [entry.get("curiosity", 0) for entry in meta_history]
        fuel = [entry.get("fuel", 0) for entry in meta_history]
        discoveries = [entry.get("discoveries", 0) for entry in meta_history]
        
        # Plot 1: Metacognitive metrics
        ax1 = fig.add_subplot(gs[0], facecolor='#1E1E1E')
        
        # Plot each metric with custom styling
        ax1.plot(iterations, self_awareness, 'o-', color='#3498DB', 
                linewidth=2, markersize=8, label='Self-awareness')
        ax1.plot(iterations, confidence, 's-', color='#2ECC71', 
                linewidth=2, markersize=8, label='Confidence')
        ax1.plot(iterations, curiosity, '^-', color='#E74C3C', 
                linewidth=2, markersize=8, label='Curiosity')
        
        # Mark discovery points
        for i, d in enumerate(discoveries):
            if i > 0 and d > discoveries[i-1]:
                ax1.plot(iterations[i], confidence[i], 'o', color='gold', 
                        markersize=15, alpha=0.8)
                ax1.text(iterations[i], confidence[i]+0.05, "Discovery!", 
                        color='gold', ha='center', fontweight='bold')
        
        # Style the plot
        ax1.set_xlabel('Iteration', color='white', fontsize=12)
        ax1.set_ylabel('Metric Value', color='white', fontsize=12)
        ax1.set_title('Metacognitive Metrics During Discovery', color='white', fontsize=14)
        ax1.set_ylim(0, 1.1)
        ax1.grid(True, linestyle='--', alpha=0.3)
        ax1.tick_params(colors='white')
        
        # Add legend with custom styling
        legend = ax1.legend(loc='upper left', facecolor='#1E1E1E', edgecolor='white')
        for text in legend.get_texts():
            text.set_color('white')
        
        for spine in ax1.spines.values():
            spine.set_color('white')
        
        # Plot 2: Fuel level
        ax2 = fig.add_subplot(gs[1], facecolor='#1E1E1E')
        
        # Create gradient colors based on fuel level
        norm = plt.Normalize(min(fuel), max(fuel))
        colors = self.color_maps["energy"](norm(fuel))
        
        # Plot fuel level with gradient colors
        for i in range(len(iterations)-1):
            ax2.plot(iterations[i:i+2], fuel[i:i+2], '-', color=colors[i], linewidth=3)
        
        # Add markers
        ax2.scatter(iterations, fuel, c=fuel, cmap=self.color_maps["energy"], 
                   s=100, edgecolor='white', zorder=5)
        
        # Style the plot
        ax2.set_xlabel('Iteration', color='white', fontsize=12)
        ax2.set_ylabel('Fuel Level', color='white', fontsize=12)
        ax2.set_title('Fuel Consumption During Discovery', color='white', fontsize=14)
        ax2.grid(True, linestyle='--', alpha=0.3)
        ax2.tick_params(colors='white')
        
        for spine in ax2.spines.values():
            spine.set_color('white')
        
        # Adjust layout
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path:
            fig.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor='none', dpi=self.dpi)
            print(f"Timeline visualization saved to {save_path}")
        
        # Store current figure
        self.current_figure = fig
        
        return fig
    
    def show(self):
        """Display all figures"""
        plt.show()

# Example usage
if __name__ == "__main__":
    # Create sample data
    lengths = [0.5, 1.0, 1.5, 2.0]
    angles = [np.pi/12, np.pi/6, np.pi/4, np.pi/3]
    periods = [1.42, 2.01, 2.46, 2.83]
    
    # Create visualizer
    visualizer = AIVisualizer()
    
    # Create pendulum animation
    anim = visualizer.animate_pendulum(lengths, angles, periods, 
                                     save_path="pendulum_animation.mp4")
    
    # Show visualization
    visualizer.show()
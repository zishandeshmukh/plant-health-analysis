import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Tuple, Optional
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import logging

logger = logging.getLogger(__name__)

class ResultVisualizer:
    """
    Utility class for visualizing detection and classification results
    """
    
    def __init__(self):
        # Color scheme for different elements
        self.colors = {
            'healthy': (0, 255, 0),      # Green
            'diseased': (0, 0, 255),     # Red
            'unknown': (128, 128, 128),   # Gray
            'bbox': (255, 255, 0),       # Yellow
            'text_bg': (0, 0, 0),        # Black
            'text': (255, 255, 255)      # White
        }
        
        # Disease severity colors
        self.severity_colors = {
            'Low': (0, 255, 0),          # Green
            'Medium': (255, 165, 0),     # Orange  
            'High': (255, 0, 0),         # Red
            'Very High': (139, 0, 0),    # Dark Red
            'Unknown': (128, 128, 128)   # Gray
        }
    
    def draw_detections(self, image: np.ndarray, 
                       results: List[Dict[str, Any]], 
                       show_confidence: bool = True,
                       show_plant_type: bool = True) -> np.ndarray:
        """
        Draw bounding boxes and labels on the image
        
        Args:
            image: Input image
            results: Detection and classification results
            show_confidence: Whether to show confidence scores
            show_plant_type: Whether to show plant type
            
        Returns:
            Image with drawn annotations
        """
        img_with_annotations = image.copy()
        
        for i, result in enumerate(results):
            x1, y1, x2, y2 = result['bbox']
            plant_type = result.get('plant_type', 'Unknown')
            disease = result.get('disease', 'Unknown')
            disease_conf = result.get('disease_confidence', 0.0)
            plant_conf = result.get('plant_confidence', 0.0)
            
            # Choose color based on health status
            if disease == 'Healthy':
                bbox_color = self.colors['healthy']
                label_color = self.colors['healthy']
            elif disease != 'Unknown':
                bbox_color = self.colors['diseased']
                label_color = self.colors['diseased']
            else:
                bbox_color = self.colors['unknown']
                label_color = self.colors['unknown']
            
            # Draw bounding box
            cv2.rectangle(img_with_annotations, (x1, y1), (x2, y2), bbox_color, 3)
            
            # Prepare labels
            labels = []
            if show_plant_type:
                if show_confidence:
                    labels.append(f"{plant_type} ({plant_conf:.2f})")
                else:
                    labels.append(plant_type)
            
            if show_confidence:
                labels.append(f"{disease} ({disease_conf:.2f})")
            else:
                labels.append(disease)
            
            # Draw labels
            y_offset = y1 - 10
            for label in labels:
                # Calculate label dimensions
                font_scale = 0.7
                thickness = 2
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )
                
                # Draw label background
                cv2.rectangle(
                    img_with_annotations,
                    (x1, y_offset - label_height - baseline - 5),
                    (x1 + label_width + 10, y_offset + 5),
                    label_color,
                    -1
                )
                
                # Draw label text
                cv2.putText(
                    img_with_annotations,
                    label,
                    (x1 + 5, y_offset - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    self.colors['text'],
                    thickness
                )
                
                y_offset -= (label_height + baseline + 10)
            
            # Draw detection number
            cv2.circle(img_with_annotations, (x1 + 15, y1 + 15), 15, bbox_color, -1)
            cv2.putText(
                img_with_annotations,
                str(i + 1),
                (x1 + 10, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                self.colors['text'],
                2
            )
        
        return img_with_annotations
    
    def create_confidence_chart(self, results: List[Dict[str, Any]]) -> plt.Figure:
        """
        Create a bar chart showing confidence scores for all detections
        
        Args:
            results: Detection results
            
        Returns:
            Matplotlib figure
        """
        if not results:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, 'No detections found', ha='center', va='center')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            return fig
        
        # Prepare data
        detection_names = []
        disease_confidences = []
        plant_confidences = []
        colors = []
        
        for i, result in enumerate(results):
            detection_names.append(f"Detection {i+1}")
            disease_confidences.append(result.get('disease_confidence', 0))
            plant_confidences.append(result.get('plant_confidence', 0))
            
            # Color based on health status
            if result.get('disease') == 'Healthy':
                colors.append('green')
            else:
                colors.append('red')
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # Disease confidence chart
        bars1 = ax1.bar(detection_names, disease_confidences, color=colors, alpha=0.7)
        ax1.set_title('Disease Classification Confidence', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Confidence Score')
        ax1.set_ylim(0, 1)
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, conf in zip(bars1, disease_confidences):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{conf:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Plant detection confidence chart
        bars2 = ax2.bar(detection_names, plant_confidences, color='blue', alpha=0.7)
        ax2.set_title('Plant Detection Confidence', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Detections')
        ax2.set_ylabel('Confidence Score')
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, conf in zip(bars2, plant_confidences):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{conf:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def create_disease_distribution_pie(self, results: List[Dict[str, Any]]) -> plt.Figure:
        """
        Create a pie chart showing disease distribution
        
        Args:
            results: Detection results
            
        Returns:
            Matplotlib figure
        """
        if not results:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, 'No detections found', ha='center', va='center')
            return fig
        
        # Count diseases
        disease_counts = {}
        for result in results:
            disease = result.get('disease', 'Unknown')
            disease_counts[disease] = disease_counts.get(disease, 0) + 1
        
        # Prepare data
        labels = list(disease_counts.keys())
        sizes = list(disease_counts.values())
        colors = ['green' if label == 'Healthy' else 'red' for label in labels]
        
        # Create pie chart
        fig, ax = plt.subplots(figsize=(10, 8))
        wedges, texts, autotexts = ax.pie(
            sizes, 
            labels=labels, 
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            textprops={'fontsize': 12}
        )
        
        ax.set_title('Disease Distribution', fontsize=16, fontweight='bold')
        
        # Make percentage text bold
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        return fig
    
    def create_severity_heatmap(self, results: List[Dict[str, Any]]) -> plt.Figure:
        """
        Create a heatmap showing disease severity
        
        Args:
            results: Detection results with severity information
            
        Returns:
            Matplotlib figure
        """
        # Prepare data matrix
        diseases = set()
        severities = set()
        
        for result in results:
            disease = result.get('disease', 'Unknown')
            if disease != 'Healthy' and disease != 'Unknown':
                diseases.add(disease)
                severity = result.get('recommendations', {}).get('severity', 'Unknown')
                severities.add(severity)
        
        if not diseases:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, 'No diseases detected', ha='center', va='center')
            return fig
        
        diseases = sorted(list(diseases))
        severities = sorted(list(severities))
        
        # Create matrix
        matrix = np.zeros((len(diseases), len(severities)))
        
        for result in results:
            disease = result.get('disease', 'Unknown')
            if disease in diseases:
                severity = result.get('recommendations', {}).get('severity', 'Unknown')
                if severity in severities:
                    i = diseases.index(disease)
                    j = severities.index(severity)
                    matrix[i][j] += 1
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(
            matrix,
            xticklabels=severities,
            yticklabels=diseases,
            annot=True,
            fmt='g',
            cmap='Reds',
            ax=ax
        )
        
        ax.set_title('Disease Severity Distribution', fontsize=16, fontweight='bold')
        ax.set_xlabel('Severity Level')
        ax.set_ylabel('Disease Type')
        
        return fig
    
    def create_detection_summary_card(self, results: List[Dict[str, Any]]) -> str:
        """
        Create an HTML summary card for detections
        
        Args:
            results: Detection results
            
        Returns:
            HTML string for the summary card
        """
        total_detections = len(results)
        healthy_count = sum(1 for r in results if r.get('disease') == 'Healthy')
        diseased_count = total_detections - healthy_count
        
        # Calculate average confidence
        avg_confidence = np.mean([r.get('disease_confidence', 0) for r in results]) if results else 0
        
        # Find most common disease
        diseases = [r.get('disease', 'Unknown') for r in results if r.get('disease') != 'Healthy']
        most_common_disease = max(set(diseases), key=diseases.count) if diseases else 'None'
        
        html = f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    color: white; padding: 20px; border-radius: 15px; margin: 10px 0;">
            <h3 style="margin: 0 0 15px 0;">🔍 Detection Summary</h3>
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px;">
                <div style="text-align: center;">
                    <h2 style="margin: 0; font-size: 2em;">{total_detections}</h2>
                    <p style="margin: 5px 0 0 0;">Total Detections</p>
                </div>
                <div style="text-align: center;">
                    <h2 style="margin: 0; font-size: 2em; color: #4ade80;">{healthy_count}</h2>
                    <p style="margin: 5px 0 0 0;">Healthy Plants</p>
                </div>
                <div style="text-align: center;">
                    <h2 style="margin: 0; font-size: 2em; color: #f87171;">{diseased_count}</h2>
                    <p style="margin: 5px 0 0 0;">Diseased Plants</p>
                </div>
                <div style="text-align: center;">
                    <h2 style="margin: 0; font-size: 2em;">{avg_confidence:.1%}</h2>
                    <p style="margin: 5px 0 0 0;">Avg. Confidence</p>
                </div>
            </div>
            {f'<p style="margin: 15px 0 0 0; text-align: center;"><strong>Most Common Issue:</strong> {most_common_disease}</p>' if most_common_disease != 'None' else ''}
        </div>
        """
        
        return html
    
    def create_recommendation_card(self, recommendations: Dict[str, Any], 
                                 disease: str, plant_type: str) -> str:
        """
        Create an HTML card for treatment recommendations
        
        Args:
            recommendations: Treatment recommendations
            disease: Detected disease
            plant_type: Plant type
            
        Returns:
            HTML string for the recommendation card
        """
        if disease == 'Healthy':
            card_color = "#10b981"  # Green
            icon = "🌿"
            title = "Healthy Plant Detected"
        else:
            card_color = "#ef4444"  # Red
            icon = "🚨"
            title = f"{disease} Detected"
        
        html = f"""
        <div style="background: {card_color}; color: white; padding: 20px; 
                    border-radius: 15px; margin: 10px 0;">
            <h3 style="margin: 0 0 15px 0;">{icon} {title}</h3>
            <p style="margin: 0 0 10px 0;"><strong>Plant:</strong> {plant_type}</p>
        """
        
        if disease != 'Healthy':
            severity = recommendations.get('severity', 'Unknown')
            severity_color = {
                'Low': '#10b981', 'Medium': '#f59e0b', 
                'High': '#ef4444', 'Very High': '#7c2d12'
            }.get(severity, '#6b7280')
            
            html += f"""
            <p style="margin: 0 0 10px 0;">
                <strong>Severity:</strong> 
                <span style="background: {severity_color}; padding: 2px 8px; 
                             border-radius: 12px; font-size: 0.9em;">{severity}</span>
            </p>
            """
            
            if recommendations.get('remedies'):
                html += f"""
                <div style="margin: 15px 0;">
                    <strong>💊 Treatment:</strong>
                    <ul style="margin: 5px 0 0 20px;">
                """
                for remedy in recommendations['remedies']:
                    html += f"<li>{remedy}</li>"
                html += "</ul></div>"
            
            if recommendations.get('prevention'):
                html += f"""
                <div style="margin: 15px 0;">
                    <strong>🛡️ Prevention:</strong>
                    <p style="margin: 5px 0 0 0;">{recommendations['prevention']}</p>
                </div>
                """
        
        # Fertilizer recommendations
        if recommendations.get('fertilizers'):
            html += f"""
            <div style="margin: 15px 0;">
                <strong>🌾 Recommended Fertilizers:</strong>
                <ul style="margin: 5px 0 0 20px;">
            """
            for fertilizer in recommendations['fertilizers']:
                html += f"<li>{fertilizer}</li>"
            html += "</ul></div>"
        
        if recommendations.get('disease_fertilizer'):
            html += f"""
            <div style="margin: 15px 0;">
                <strong>🧪 Disease-specific fertilizer:</strong>
                <p style="margin: 5px 0 0 0;">{recommendations['disease_fertilizer']}</p>
            </div>
            """
        
        html += "</div>"
        return html
    
    def create_performance_metrics(self, inference_time: float, 
                                 model_info: Dict[str, Any]) -> str:
        """
        Create performance metrics display
        
        Args:
            inference_time: Time taken for inference
            model_info: Model information
            
        Returns:
            HTML string for metrics display
        """
        # Determine performance status
        if inference_time < 1.0:
            perf_color = "#10b981"  # Green - Excellent
            perf_status = "Excellent"
        elif inference_time < 2.0:
            perf_color = "#f59e0b"  # Yellow - Good
            perf_status = "Good"
        elif inference_time < 3.0:
            perf_color = "#ef4444"  # Red - Acceptable
            perf_status = "Acceptable"
        else:
            perf_color = "#7c2d12"  # Dark red - Slow
            perf_status = "Slow"
        
        html = f"""
        <div style="background: linear-gradient(135deg, #1f2937 0%, #374151 100%); 
                    color: white; padding: 15px; border-radius: 10px; margin: 10px 0;">
            <h4 style="margin: 0 0 10px 0;">⚡ Performance Metrics</h4>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; text-align: center;">
                <div>
                    <div style="font-size: 1.5em; color: {perf_color};">{inference_time:.2f}s</div>
                    <div style="font-size: 0.8em; opacity: 0.8;">Inference Time</div>
                </div>
                <div>
                    <div style="font-size: 1.5em; color: {perf_color};">{perf_status}</div>
                    <div style="font-size: 0.8em; opacity: 0.8;">Performance</div>
                </div>
                <div>
                    <div style="font-size: 1.5em; color: #60a5fa;">{model_info.get('device', 'Unknown')}</div>
                    <div style="font-size: 0.8em; opacity: 0.8;">Device</div>
                </div>
            </div>
        </div>
        """
        
        return html


class StreamlitVisualizer:
    """
    Streamlit-specific visualization utilities
    """
    
    def __init__(self):
        self.visualizer = ResultVisualizer()
    
    def display_results_with_charts(self, results: List[Dict[str, Any]], 
                                   processed_image: np.ndarray,
                                   inference_time: float):
        """
        Display comprehensive results with charts in Streamlit
        
        Args:
            results: Analysis results
            processed_image: Image with annotations
            inference_time: Time taken for inference
        """
        # Main results display
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Convert BGR to RGB for display
            img_rgb = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
            st.image(img_rgb, caption="Detection Results", use_column_width=True)
        
        with col2:
            # Summary metrics
            st.markdown(
                self.visualizer.create_detection_summary_card(results),
                unsafe_allow_html=True
            )
            
            # Performance metrics
            model_info = {'device': 'CPU'}  # Simplified
            st.markdown(
                self.visualizer.create_performance_metrics(inference_time, model_info),
                unsafe_allow_html=True
            )
        
        # Charts section
        if results:
            st.markdown("---")
            st.subheader("📊 Analysis Charts")
            
            tab1, tab2, tab3 = st.tabs(["Confidence Scores", "Disease Distribution", "Severity Analysis"])
            
            with tab1:
                fig = self.visualizer.create_confidence_chart(results)
                st.pyplot(fig, use_container_width=True)
            
            with tab2:
                fig = self.visualizer.create_disease_distribution_pie(results)
                st.pyplot(fig, use_container_width=True)
            
            with tab3:
                fig = self.visualizer.create_severity_heatmap(results)
                st.pyplot(fig, use_container_width=True)
    
    def display_detailed_recommendations(self, results: List[Dict[str, Any]]):
        """
        Display detailed recommendations for each detection
        
        Args:
            results: Analysis results
        """
        st.markdown("---")
        st.subheader("📋 Detailed Recommendations")
        
        for i, result in enumerate(results):
            plant_type = result.get('plant_type', 'Unknown')
            disease = result.get('disease', 'Unknown')
            recommendations = result.get('recommendations', {})
            
            # Create expandable section for each detection
            with st.expander(f"Detection {i+1}: {plant_type} - {disease}"):
                st.markdown(
                    self.visualizer.create_recommendation_card(
                        recommendations, disease, plant_type
                    ),
                    unsafe_allow_html=True
                )
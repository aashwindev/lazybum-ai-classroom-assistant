class LazyBumApp {
    constructor() {
        this.ws = null;
        this.mediaRecorder = null;
        this.audioStream = null;
        this.isRecording = false;
        this.audioChunks = [];
        
        // DOM elements
        this.startBtn = document.getElementById('startBtn');
        this.stopBtn = document.getElementById('stopBtn');
        this.generateNotesBtn = document.getElementById('generateNotesBtn');
        this.status = document.getElementById('status');
        this.recordingIndicator = document.getElementById('recording-indicator');
        this.connectionStatus = document.getElementById('connectionStatus');
        this.transcript = document.getElementById('transcript');
        this.answers = document.getElementById('answers');
        this.questions = document.getElementById('questions');
        this.clearTranscriptBtn = document.getElementById('clearTranscript');
        
        this.initializeEventListeners();
        this.aiStreamBuffer = '';
    }
    
    initializeEventListeners() {
        this.startBtn.addEventListener('click', () => this.startListening());
        this.stopBtn.addEventListener('click', () => this.stopListening());
        this.generateNotesBtn.addEventListener('click', () => this.generateNotes());
        this.clearTranscriptBtn.addEventListener('click', () => this.clearTranscript());
    }
    
    async startListening() {
        try {
            // Request microphone access
            this.audioStream = await navigator.mediaDevices.getUserMedia({ 
                audio: {
                    sampleRate: 16000,
                    channelCount: 1,
                    echoCancellation: true,
                    noiseSuppression: true
                }
            });
            
            // Connect to WebSocket
            await this.connectWebSocket();
            
            // Start recording
            this.startRecording();
            
            this.updateUI('recording');
            this.status.textContent = 'Listening...';
            
        } catch (error) {
            console.error('Error starting recording:', error);
            this.showError('Failed to start recording: ' + error.message);
        }
    }
    
    async connectWebSocket() {
        return new Promise((resolve, reject) => {
            const wsUrl = `ws://${window.location.host}/ws`;
            this.ws = new WebSocket(wsUrl);
            
            this.ws.onopen = () => {
                console.log('WebSocket connected');
                this.connectionStatus.textContent = 'Connected';
                this.connectionStatus.className = 'connected';
                resolve();
            };
            
            this.ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                this.handleWebSocketMessage(data);
            };
            
            this.ws.onclose = () => {
                console.log('WebSocket disconnected');
                this.connectionStatus.textContent = 'Disconnected';
                this.connectionStatus.className = 'disconnected';
            };
            
            this.ws.onerror = (error) => {
                console.error('WebSocket error:', error);
                reject(error);
            };
        });
    }
    
    startRecording() {
        // Create AudioContext for continuous streaming
        this.audioContext = new (window.AudioContext || window.webkitAudioContext)({
            sampleRate: 16000
        });
        
        this.isRecording = true;
        
        // Create audio processing pipeline
        this.setupAudioProcessing();
    }
    
    async setupAudioProcessing() {
        try {
            const source = this.audioContext.createMediaStreamSource(this.audioStream);
            
            // Create ScriptProcessorNode for continuous audio processing
            const processor = this.audioContext.createScriptProcessor(4096, 1, 1);
            
            processor.onaudioprocess = (event) => {
                if (!this.isRecording) return;
                
                const inputBuffer = event.inputBuffer;
                const inputData = inputBuffer.getChannelData(0);
                
                // Convert to PCM16 format for OpenAI Realtime API
                const pcm16Data = this.convertToPCM16(inputData);
                
                // Stream to backend continuously
                this.streamAudioData(pcm16Data);
            };
            
            source.connect(processor);
            processor.connect(this.audioContext.destination);
            
            this.audioProcessor = processor;
            
        } catch (error) {
            console.error('Error setting up audio processing:', error);
            this.showError('Audio processing setup failed: ' + error.message);
        }
    }
    
    convertToPCM16(float32Array) {
        const buffer = new ArrayBuffer(float32Array.length * 2);
        const view = new DataView(buffer);
        
        for (let i = 0; i < float32Array.length; i++) {
            const sample = Math.max(-1, Math.min(1, float32Array[i]));
            view.setInt16(i * 2, sample * 0x7FFF, true);
        }
        
        return buffer;
    }
    
    streamAudioData(pcm16Data) {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            const base64Audio = btoa(String.fromCharCode(...new Uint8Array(pcm16Data)));
            
            this.ws.send(JSON.stringify({
                type: 'audio_stream',
                audio: base64Audio
            }));
        }
    }
    
    stopListening() {
        this.isRecording = false;
        
        if (this.audioProcessor) {
            this.audioProcessor.disconnect();
        }
        
        if (this.audioContext) {
            this.audioContext.close();
        }
        
        if (this.audioStream) {
            this.audioStream.getTracks().forEach(track => track.stop());
        }
        
        if (this.ws) {
            this.ws.close();
        }
        
        this.updateUI('stopped');
        this.status.textContent = 'Stopped';
    }
    
    generateNotes() {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({
                type: 'generate_notes'
            }));
            this.status.textContent = 'Generating notes...';
        }
    }
    
    handleWebSocketMessage(data) {
        switch (data.type) {
            case 'transcript':
                this.addTranscript(data.text);
                break;
                
            case 'speech_started':
                this.updateSpeechIndicator(true);
                break;
                
            case 'speech_stopped':
                this.updateSpeechIndicator(false);
                break;
                
            case 'ai_stream_chunk':
                this.handleAIStreamChunk(data.content);
                break;
                
            case 'ai_analysis':
                this.updateAIAnalysis(data.data);
                break;
                
            case 'ai_response_raw':
                this.handleRawAIResponse(data.content);
                break;
                
            case 'notes_generated':
                this.handleNotesGenerated(data.pdf_url);
                break;
                
            case 'error':
                this.showError(data.message);
                break;
        }
    }
    
    updateSpeechIndicator(isSpeaking) {
        const indicator = this.recordingIndicator;
        if (isSpeaking) {
            indicator.style.backgroundColor = '#48bb78'; // Green for speech detected
            this.status.textContent = 'Speech detected...';
        } else {
            indicator.style.backgroundColor = '#4299e1'; // Blue for listening
            this.status.textContent = 'Listening...';
        }
    }
    
    addTranscript(text) {
        if (this.transcript.querySelector('.placeholder')) {
            this.transcript.innerHTML = '';
        }
        
        const chunk = document.createElement('div');
        chunk.className = 'transcript-chunk';
        chunk.textContent = text;
        
        this.transcript.appendChild(chunk);
        this.transcript.scrollTop = this.transcript.scrollHeight;
    }
    
    handleAIStreamChunk(content) {
        this.aiStreamBuffer += content;
        
        // Try to parse JSON from buffer
        try {
            const jsonStart = this.aiStreamBuffer.indexOf('{');
            const jsonEnd = this.aiStreamBuffer.lastIndexOf('}');
            
            if (jsonStart !== -1 && jsonEnd > jsonStart) {
                const jsonStr = this.aiStreamBuffer.substring(jsonStart, jsonEnd + 1);
                const parsed = JSON.parse(jsonStr);
                
                if (parsed.answer_to_lecturer || parsed.question_for_student) {
                    this.updateAIAnalysis(parsed);
                    this.aiStreamBuffer = '';
                }
            }
        } catch (e) {
            // Continue buffering
        }
    }
    
    updateAIAnalysis(data) {
        if (data.answer_to_lecturer) {
            this.addAnswer(data.answer_to_lecturer);
        }
        
        if (data.question_for_student) {
            this.addQuestion(data.question_for_student);
        }
    }
    
    handleRawAIResponse(content) {
        // Fallback for when JSON parsing fails
        this.addAnswer(content);
    }
    
    addAnswer(answer) {
        if (this.answers.querySelector('.placeholder')) {
            this.answers.innerHTML = '';
        }
        
        const answerItem = document.createElement('div');
        answerItem.className = 'answer-item';
        answerItem.textContent = answer;
        
        this.answers.insertBefore(answerItem, this.answers.firstChild);
    }
    
    addQuestion(question) {
        if (this.questions.querySelector('.placeholder')) {
            this.questions.innerHTML = '';
        }
        
        const questionItem = document.createElement('div');
        questionItem.className = 'question-item';
        questionItem.textContent = question;
        
        this.questions.insertBefore(questionItem, this.questions.firstChild);
    }
    
    handleNotesGenerated(pdfUrl) {
        this.status.textContent = 'Notes generated!';
        
        // Create download link
        const downloadLink = document.createElement('a');
        downloadLink.href = pdfUrl;
        downloadLink.download = 'lecture_notes.pdf';
        downloadLink.textContent = 'Download Lecture Notes';
        downloadLink.className = 'btn btn-success';
        downloadLink.style.marginLeft = '10px';
        
        const controls = document.querySelector('.controls');
        const existingLink = controls.querySelector('a');
        if (existingLink) {
            existingLink.remove();
        }
        controls.appendChild(downloadLink);
        
        // Auto-trigger download
        downloadLink.click();
    }
    
    clearTranscript() {
        this.transcript.innerHTML = '<p class="placeholder">Audio transcription will appear here in real-time...</p>';
    }
    
    showError(message) {
        const errorDiv = document.createElement('div');
        errorDiv.className = 'error-message';
        errorDiv.textContent = 'Error: ' + message;
        
        // Add to transcript panel
        if (this.transcript.querySelector('.placeholder')) {
            this.transcript.innerHTML = '';
        }
        this.transcript.appendChild(errorDiv);
        
        console.error('LazyBum Error:', message);
    }
    
    updateUI(state) {
        switch (state) {
            case 'recording':
                this.startBtn.disabled = true;
                this.stopBtn.disabled = false;
                this.generateNotesBtn.disabled = false;
                this.recordingIndicator.classList.add('active');
                break;
                
            case 'stopped':
                this.startBtn.disabled = false;
                this.stopBtn.disabled = true;
                this.recordingIndicator.classList.remove('active');
                break;
        }
    }
}

// Initialize the app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    const app = new LazyBumApp();
    
    // Check for browser compatibility
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        document.body.innerHTML = `
            <div style="text-align: center; padding: 50px; color: #e53e3e;">
                <h2>Browser Not Supported</h2>
                <p>Your browser doesn't support the required Web Audio API features.</p>
                <p>Please use Chrome, Firefox, or Safari.</p>
            </div>
        `;
    }
});

// Handle page unload
window.addEventListener('beforeunload', () => {
    if (window.lazyBumApp && window.lazyBumApp.isRecording) {
        window.lazyBumApp.stopListening();
    }
});

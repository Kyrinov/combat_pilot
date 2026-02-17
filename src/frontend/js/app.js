// TACOPS Application Controller
const app = {
    state: {
        messages: [],
        isLoading: false,
        scenarioName: null
    },

    init() {
        // Load saved scenario from localStorage
        const savedScenario = localStorage.getItem('tacops_scenario');
        if (savedScenario) {
            this.state.scenarioName = savedScenario;
            updateScenarioNameUI(savedScenario);
        }

        // Setup event listeners (deferred script is already fired by this point)
        this.setupNavigation();
        this.setupChatInteraction();
    },

    setupNavigation() {
        // Handle navigation links
        document.querySelectorAll('.app-bar-list a').forEach(link => {
            link.addEventListener('click', (e) => {
                e.preventDefault();
                const href = link.getAttribute('href');
                if (href !== '/') {
                    window.location.href = href;
                }
            });
        });
    },

    setupChatInteraction() {
        const chatForm = document.getElementById('chat-form');
        const messageInput = document.getElementById('message-input');
        const scenarioInput = document.getElementById('scenario-name');

        if (chatForm && messageInput) {
            // Handle message submission
            chatForm.addEventListener('submit', async (e) => {
                e.preventDefault();
                await this.sendMessage();
            });

            // Auto-resize textarea
            messageInput.addEventListener('input', function() {
                this.style.height = 'auto';
                this.style.height = Math.min(this.scrollHeight, 200) + 'px';
            });
        }

        // Scenario name handling
        if (scenarioInput) {
            scenarioInput.addEventListener('input', (e) => {
                this.state.scenarioName = e.target.value.trim();
                if (this.state.scenarioName) {
                    localStorage.setItem('tacops_scenario', this.state.scenarioName);
                } else {
                    localStorage.removeItem('tacops_scenario');
                }
            });
        }
    },

    async sendMessage() {
        const messageInput = document.getElementById('message-input');
        const message = messageInput.value.trim();

        if (!message || this.state.isLoading) return;

        // Clear input
        messageInput.value = '';

        // Add user message
        this.addMessage({
            type: 'user',
            content: message,
            timestamp: new Date().toISOString()
        });

        this.state.isLoading = true;
        showLoadingIndicator();

        try {
            const response = await fetch('/api/chat/tactical-query', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    situation: message,
                    scenario_name: this.state.scenarioName || null,
                    parameters: null,
                    coa_count: 3
                })
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail?.message || 'Failed to get response');
            }

            const data = await response.json();

            if (data.status === 'error') {
                throw new Error(data.error || 'Unknown error occurred');
            }

            // Build full response text from structured components
            let fullResponse = '';
            if (data.courses_of_action && data.courses_of_action.length > 0) {
                fullResponse += '**COURSES OF ACTION**\n';
                data.courses_of_action.forEach((coa, index) => {
                    fullResponse += `3. ${coa.concept}\n`;
                    fullResponse += `   Advantages: ${coa.advantages.join(', ')}\n`;
                    fullResponse += `   Disadvantages: ${coa.disadvantages.join(', ')}\n`;
                    fullResponse += `   Risk Level: ${coa.risk_level}\n\n`;
                });
            }

            if (data.analysis) {
                fullResponse = data.analysis;
            }

            // Add assistant message with the full response
            this.addMessage({
                type: 'assistant',
                content: fullResponse || 'No response generated',
                timestamp: new Date().toISOString(),
                scenario_name: data.scenario_name
            });

        } catch (error) {
            console.error('Chat error:', error);
            this.addMessage({
                type: 'error',
                content: `Error: ${error.message}. Please try again.`,
                timestamp: new Date().toISOString()
            });
        } finally {
            this.state.isLoading = false;
            hideLoadingIndicator();
        }
    },

    addMessage(message) {
        const chatContainer = document.getElementById('chat-container');
        if (!chatContainer) return;

        const messageElement = document.createElement('div');
        messageElement.className = `chat-message ${message.type}`;
        messageElement.dataset.timestamp = message.timestamp;

        let content = '';

        if (message.type === 'user') {
            content = `
                <div class="message-header">
                    <strong>You</strong>
                    <span class="message-time">${formatTime(message.timestamp)}</span>
                </div>
                <div class="message-body">${escapeHtml(message.content)}</div>
            `;
        } else if (message.type === 'assistant') {
            content = `
                <div class="message-header">
                    <strong>TACOPS Advisor</strong>
                    <span class="message-time">${formatTime(message.timestamp)}</span>
                </div>
                <div class="message-body markdown-content">${parseMarkdown(message.content)}</div>
            `;
        } else if (message.type === 'error') {
            content = `
                <div class="message-header">
                    <strong>Error</strong>
                    <span class="message-time">${formatTime(message.timestamp)}</span>
                </div>
                <div class="message-body error">${escapeHtml(message.content)}</div>
            `;
        }

        messageElement.innerHTML = content;
        chatContainer.appendChild(messageElement);
        chatContainer.scrollTop = chatContainer.scrollHeight;

        this.state.messages.push(message);
    }
};

// Utility functions
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatTime(timestamp) {
    const date = new Date(timestamp);
    return date.toLocaleTimeString('en-CA', { hour: '2-digit', minute: '2-digit' });
}

function parseMarkdown(text) {
    let html = escapeHtml(text);

    // Bold text
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

    // Lists
    html = html.replace(/^[0-9]+\. /gm, '<ol><li>');
    html = html.replace(/^[a-z]+\./gm, '<ol><li>');
    html = html.replace(/[\n]+(?=<\/ol>)/g, '</li></ol>');

    return html;
}

function showLoadingIndicator() {
    const chatContainer = document.getElementById('chat-container');
    if (!chatContainer) return;

    const loadingElement = document.createElement('div');
    loadingElement.id = 'loading-indicator';
    loadingElement.className = 'chat-message assistant';
    loadingElement.innerHTML = `
        <div class="message-header">
            <strong>TACOPS Advisor</strong>
            <span class="message-time">${new Date().toLocaleTimeString('en-CA', { hour: '2-digit', minute: '2-digit' })}</span>
        </div>
        <div class="message-body">
            <div class="loading-dots">
                <span></span><span></span><span></span>
            </div>
            <p>Analyzing tactical situation...</p>
        </div>
    `;
    chatContainer.appendChild(loadingElement);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function hideLoadingIndicator() {
    const loadingElement = document.getElementById('loading-indicator');
    if (loadingElement) {
        loadingElement.remove();
    }
}

function updateScenarioNameUI(name) {
    const scenarioDisplay = document.getElementById('scenario-display');
    if (scenarioDisplay && name) {
        scenarioDisplay.textContent = `Scenario: ${name}`;
        scenarioDisplay.classList.remove('hidden');
    }
}

// Initialize on load
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => app.init());
} else {
    app.init();
}
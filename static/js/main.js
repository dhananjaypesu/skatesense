// ============================================================
// NAVBAR TOGGLE
// ============================================================
document.addEventListener('DOMContentLoaded', function() {
    const navToggle = document.querySelector('.nav-toggle');
    const navLinks = document.querySelector('.nav-links');
    
    if (navToggle) {
        navToggle.addEventListener('click', function() {
            navLinks.classList.toggle('active');
            const icon = this.querySelector('i');
            icon.classList.toggle('fa-bars');
            icon.classList.toggle('fa-times');
        });
    }
});

// ============================================================
// FLASH MESSAGES AUTO-DISMISS
// ============================================================
document.addEventListener('DOMContentLoaded', function() {
    const flashMessages = document.querySelectorAll('.flash-message');
    
    flashMessages.forEach(function(message) {
        // Auto dismiss after 5 seconds
        setTimeout(function() {
            message.style.opacity = '0';
            message.style.transform = 'translateX(100%)';
            setTimeout(function() {
                message.remove();
            }, 300);
        }, 5000);
        
        // Close button
        const closeBtn = message.querySelector('.flash-close');
        if (closeBtn) {
            closeBtn.addEventListener('click', function() {
                message.style.opacity = '0';
                message.style.transform = 'translateX(100%)';
                setTimeout(function() {
                    message.remove();
                }, 300);
            });
        }
    });
});

// ============================================================
// VIDEO FILE INPUT
// ============================================================
document.addEventListener('DOMContentLoaded', function() {
    const fileInput = document.getElementById('videoFile');
    const fileInfo = document.getElementById('fileInfo');
    
    if (fileInput) {
        fileInput.addEventListener('change', function() {
            if (this.files && this.files[0]) {
                const file = this.files[0];
                const size = (file.size / (1024 * 1024)).toFixed(2);
                const extension = file.name.split('.').pop().toUpperCase();
                
                let icon = 'fa-file-video';
                let color = 'var(--accent-orange)';
                
                if (extension === 'MP4') {
                    icon = 'fa-file-video';
                } else if (extension === 'AVI') {
                    icon = 'fa-file-video';
                } else if (extension === 'MOV') {
                    icon = 'fa-file-video';
                } else if (extension === 'MKV') {
                    icon = 'fa-file-video';
                } else if (extension === 'WEBM') {
                    icon = 'fa-file-video';
                }
                
                fileInfo.innerHTML = `
                    <i class="fas ${icon}" style="color: ${color};"></i>
                    ${file.name} (${size} MB)
                `;
                fileInfo.style.display = 'block';
            }
        });
    }
});

// ============================================================
// VIDEO CARD CLICK
// ============================================================
document.addEventListener('DOMContentLoaded', function() {
    document.querySelectorAll('.video-card').forEach(function(card) {
        const viewBtn = card.querySelector('.btn-primary');
        if (viewBtn) {
            card.addEventListener('click', function(e) {
                if (!e.target.closest('.btn') && !e.target.closest('.video-status')) {
                    viewBtn.click();
                }
            });
        }
    });
});

// ============================================================
// CONFIRM DELETE
// ============================================================
document.addEventListener('DOMContentLoaded', function() {
    document.querySelectorAll('.delete-video').forEach(function(btn) {
        btn.addEventListener('click', function(e) {
            e.preventDefault();
            if (confirm('Are you sure you want to delete this video?')) {
                const form = this.closest('form') || this.closest('.video-actions').querySelector('form');
                if (form) {
                    form.submit();
                }
            }
        });
    });
});

// ============================================================
// AUTO-REFRESH PROCESSING STATUS
// ============================================================
document.addEventListener('DOMContentLoaded', function() {
    let hasProcessing = false;
    
    document.querySelectorAll('.video-card').forEach(function(card) {
        const status = card.querySelector('.video-status');
        if (status && status.classList.contains('status-processing')) {
            hasProcessing = true;
        }
    });
    
    if (hasProcessing) {
        let checkCount = 0;
        const maxChecks = 60; // 5 minutes
        
        const interval = setInterval(function() {
            checkCount++;
            let stillProcessing = false;
            
            document.querySelectorAll('.video-card').forEach(function(card) {
                const status = card.querySelector('.video-status');
                if (status && status.classList.contains('status-processing')) {
                    stillProcessing = true;
                    const videoId = card.dataset.id;
                    
                    fetch(`/api/video/${videoId}/status`)
                        .then(response => response.json())
                        .then(data => {
                            if (data.processed) {
                                window.location.reload();
                            }
                        })
                        .catch(() => {});
                }
            });
            
            if (!stillProcessing || checkCount >= maxChecks) {
                clearInterval(interval);
                if (checkCount >= maxChecks) {
                    window.location.reload();
                }
            }
        }, 5000);
    }
});

// ============================================================
// KEYBOARD SHORTCUTS
// ============================================================
document.addEventListener('keydown', function(e) {
    // Escape to close modal if any
    if (e.key === 'Escape') {
        const modal = document.querySelector('.modal.active');
        if (modal) {
            modal.classList.remove('active');
        }
    }
});

// ============================================================
// SMOOTH SCROLL
// ============================================================
document.addEventListener('DOMContentLoaded', function() {
    document.querySelectorAll('a[href^="#"]').forEach(function(anchor) {
        anchor.addEventListener('click', function(e) {
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                e.preventDefault();
                target.scrollIntoView({ behavior: 'smooth' });
            }
        });
    });
});

// ============================================================
// DARK MODE TOGGLE (optional future feature)
// ============================================================
const darkModePreference = localStorage.getItem('darkMode');
if (darkModePreference === 'false') {
    document.documentElement.style.setProperty('--primary-dark', '#f5f6fa');
    document.documentElement.style.setProperty('--primary-medium', '#dcdde1');
    document.documentElement.style.setProperty('--primary-light', '#c8d6e5');
    document.documentElement.style.setProperty('--text-light', '#2d3436');
    document.documentElement.style.setProperty('--text-muted', '#636e72');
    document.documentElement.style.setProperty('--card-bg', 'rgba(255, 255, 255, 0.9)');
}

console.log('SkateAnalyzer - AI-Powered Figure Skating Analysis');
console.log('Version 1.0.0');
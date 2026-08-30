document.addEventListener("DOMContentLoaded", () => {
    // Check if sihData is loaded from data.js
    if (typeof sihData === 'undefined') {
        document.getElementById('card-grid').innerHTML = '<div style="color:red; padding: 2rem;">Error: Data not loaded. Please run the python export script.</div>';
        return;
    }

    const grid = document.getElementById("card-grid");
    const searchInput = document.getElementById("search-input");
    const themeFilter = document.getElementById("theme-filter");
    const catFilter = document.getElementById("category-filter");
    const sortSelect = document.getElementById("sort-select");
    const countDisplay = document.getElementById("showing-count");

    // Modal elements
    const modal = document.getElementById("ps-modal");
    const closeBtn = document.getElementById("modal-close");

    // Extract unique themes for the dropdown
    const themes = [...new Set(sihData.map(d => d.theme))].sort();
    themes.forEach(t => {
        const option = document.createElement("option");
        option.value = t;
        option.textContent = t;
        themeFilter.appendChild(option);
    });

    // Populate KPIs
    document.getElementById("kpi-total").textContent = sihData.length;
    const avgPred = Math.round(sihData.reduce((acc, curr) => acc + (curr.predicted_n || 0), 0) / sihData.length);
    document.getElementById("kpi-avg").textContent = avgPred;

    function getCompClass(n) {
        if (!n) return 'comp-med';
        if (n < 150) return 'comp-low';
        if (n < 250) return 'comp-med';
        return 'comp-high';
    }

    function getCompLabel(n) {
        if (!n) return 'Unknown';
        if (n < 150) return 'Low Competition';
        if (n < 250) return 'Moderate Competition';
        return 'High Competition';
    }

    // Normalize scores to 0-100 for progress bars
    // Feasibility is roughly -3 to 1
    function normFeas(val) {
        let v = (val + 3) / 4 * 100;
        return Math.max(0, Math.min(100, v));
    }
    // Fit is roughly -1 to 1.5
    function normFit(val) {
        let v = (val + 1) / 2.5 * 100;
        return Math.max(0, Math.min(100, v));
    }
    // Comp score is Z-score inverted (roughly -3 to 3, lower submissions = higher Z)
    function normComp(val) {
        let v = (val + 3) / 6 * 100;
        return Math.max(0, Math.min(100, v));
    }

    function renderCards(data) {
        grid.innerHTML = "";
        countDisplay.textContent = data.length;

        data.forEach(item => {
            const card = document.createElement("div");
            card.className = "ps-card glass-panel";
            
            const compClass = getCompClass(item.predicted_n);
            const compLabel = getCompLabel(item.predicted_n);

            card.innerHTML = `
                <div class="card-header">
                    <span class="ps-id">${item.ps_number}</span>
                    <span class="tag ${compClass}">${compLabel}</span>
                </div>
                <h3 class="card-title">${item.title}</h3>
                <div class="card-org">${item.organization}</div>
                
                <div class="card-metrics">
                    <div class="c-metric">
                        <span class="c-label">Predicted Vol</span>
                        <span class="c-val" style="color: var(--accent-cyan);">${item.predicted_n || 'N/A'}</span>
                    </div>
                    <div class="c-metric">
                        <span class="c-label">SFI Score</span>
                        <span class="c-val" style="color: var(--accent-purple);">${item.strategic_fit_index.toFixed(2)}</span>
                    </div>
                </div>
            `;

            card.addEventListener('click', () => openModal(item));
            grid.appendChild(card);
        });
    }

    function openModal(item) {
        document.getElementById("modal-theme").textContent = item.theme;
        document.getElementById("modal-title").textContent = item.title;
        document.getElementById("modal-org").textContent = item.organization;
        
        document.getElementById("modal-pred").textContent = item.predicted_n || 'N/A';
        document.getElementById("modal-ci").textContent = `CI: ${item.pred_lo || '?'} - ${item.pred_hi || '?'}`;
        document.getElementById("modal-sfi").textContent = item.strategic_fit_index.toFixed(3);
        
        document.getElementById("modal-rationale").textContent = item.rationale || 'No rationale available.';
        document.getElementById("modal-notes").textContent = item.disclosure_notes || 'No disclosure notes.';

        // Progress bars
        const compPct = normComp(item.competition_score);
        document.getElementById("bar-comp").style.width = '0%';
        document.getElementById("label-comp").textContent = item.competition_score.toFixed(2) + " Z";
        
        const feasPct = normFeas(item.feasibility_score);
        document.getElementById("bar-feas").style.width = '0%';
        document.getElementById("label-feas").textContent = item.feasibility_score.toFixed(2) + " Z";
        
        const fitPct = normFit(item.team_fit_score);
        document.getElementById("bar-fit").style.width = '0%';
        document.getElementById("label-fit").textContent = item.team_fit_score.toFixed(2) + " Cosine";

        modal.classList.add('active');

        // Animate bars
        setTimeout(() => {
            document.getElementById("bar-comp").style.width = compPct + '%';
            document.getElementById("bar-feas").style.width = feasPct + '%';
            document.getElementById("bar-fit").style.width = fitPct + '%';
        }, 50);
    }

    closeBtn.addEventListener('click', () => {
        modal.classList.remove('active');
    });

    modal.addEventListener('click', (e) => {
        if (e.target === modal) {
            modal.classList.remove('active');
        }
    });

    function applyFilters() {
        const query = searchInput.value.toLowerCase();
        const theme = themeFilter.value;
        const cat = catFilter.value;
        const sortMode = sortSelect.value;

        let filtered = sihData.filter(d => {
            const matchSearch = (d.title && d.title.toLowerCase().includes(query)) || 
                                (d.organization && d.organization.toLowerCase().includes(query)) ||
                                (d.ps_number && d.ps_number.toLowerCase().includes(query));
            const matchTheme = theme === "All" || d.theme === theme;
            const matchCat = cat === "All" || d.category === cat;
            return matchSearch && matchTheme && matchCat;
        });

        filtered.sort((a, b) => {
            if (sortMode === 'sfi-desc') return b.strategic_fit_index - a.strategic_fit_index;
            if (sortMode === 'sub-asc') return (a.predicted_n || 9999) - (b.predicted_n || 9999);
            if (sortMode === 'sub-desc') return (b.predicted_n || -1) - (a.predicted_n || -1);
            return 0;
        });

        renderCards(filtered);
    }

    searchInput.addEventListener('input', applyFilters);
    themeFilter.addEventListener('change', applyFilters);
    catFilter.addEventListener('change', applyFilters);
    sortSelect.addEventListener('change', applyFilters);

    // Initial render
    applyFilters();
});

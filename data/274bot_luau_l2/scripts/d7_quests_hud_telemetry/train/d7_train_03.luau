manifest {
    apiVersion = 2,
    name = "Quest Path Catalog Inspector",
    version = "1.0.0",
    author = "path-watcher",
    description = "Lists released quest paths, compares quest-tab status, and paints a clipped table.",
    category = "Telemetry",
    tags = { "quests", "paths", "clip" },
    settings = {
        includeDrafts = { type = "boolean", default = false, label = "Include draft paths" },
    },
    capabilities = {},
}

local entries: { { display: string, stages: number, journal: boolean, status: string } } = {}
local totalPaths = 0
local finished = false

return {
    tick = function(api: Api)
        local allowDrafts = api.settings.bool("includeDrafts", false)
        local paths = api.questPaths()
        totalPaths = #paths
        entries = {}
        for _, row in ipairs(paths) do
            if allowDrafts or not row.draft then
                local st = api.questStatus(row.display)
                local label = if st.ok and st.status ~= nil then st.status else (st.error or "unknown")
                table.insert(entries, {
                    display = row.display,
                    stages = #row.stages,
                    journal = row.journal,
                    status = label,
                })
            end
        end
        if not finished and api.status.tick() >= 2 then
            finished = true
            api.log("Indexed paths:", totalPaths, "visible:", #entries)
            api.stop("Catalog indexed")
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx.fillStyle = "rgba(12, 18, 28, 0.88)"
        ctx:fillRect(14, 14, 280, 126)
        ctx.strokeStyle = "#64748b"
        ctx.lineWidth = 1
        ctx:beginPath()
        ctx:moveTo(14, 38)
        ctx:lineTo(294, 38)
        ctx:stroke()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#38bdf8"
        ctx:fillText(string.format("Quest Paths (%d / %d)", #entries, totalPaths), 22, 30)

        ctx:beginPath()
        ctx:moveTo(16, 40)
        ctx:lineTo(292, 40)
        ctx:lineTo(292, 136)
        ctx:lineTo(16, 136)
        ctx:closePath()
        ctx:clip()

        ctx.font = "11px monospace"
        if #entries == 0 then
            ctx.fillStyle = "#cbd5e1"
            ctx:fillText("No quest paths returned in world", 22, 58)
        else
            for i, e in ipairs(entries) do
                if i <= 5 then
                    ctx.fillStyle = "#f8fafc"
                    local j = if e.journal then "J" else "-"
                    ctx:fillText(string.format("%s [%d/%s] %s", e.display, e.stages, j, e.status), 22, 42 + i * 17)
                end
            end
        end
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Catalog Inspector stopped:", reason, "total_paths=" .. tostring(totalPaths))
    end,
}

manifest {
    apiVersion = 2,
    name = "Skilling XP Rate Monitor",
    version = "1.0.0",
    author = "xp-tracker",
    description = "Tracks XP deltas across core gathering and cooking skills.",
    category = "Telemetry",
    tags = { "xp", "skilling", "hud" },
    settings = {
        windowTicks = { type = "number", default = 4, min = 1, max = 12, label = "Observation ticks" },
    },
    capabilities = {},
}

local TRACKED = { "Mining", "Woodcutting", "Fishing", "Cooking" }
local startXp: { [string]: number } = {}
local latest: { { skill: string, level: number, base: number, xp: number, gain: number } } = {}
local startTick: number? = nil
local elapsedTicks = 0

return {
    tick = function(api: Api)
        local t = api.status.tick()
        if startTick == nil then
            startTick = t
        end
        elapsedTicks = t - (startTick :: number)
        latest = {}
        for _, sk in ipairs(TRACKED) do
            local row = api.stat(sk)
            if row ~= nil then
                if startXp[sk] == nil then
                    startXp[sk] = row.xp
                end
                table.insert(latest, {
                    skill = sk,
                    level = row.level,
                    base = row.base,
                    xp = row.xp,
                    gain = row.xp - startXp[sk],
                })
            end
        end
        if elapsedTicks + 1 >= api.settings.num("windowTicks", 4) then
            api.stop("Monitored " .. tostring(elapsedTicks + 1) .. " ticks")
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(10, 15, 25, 0.82)"
        ctx:fillRect(520, 12, 232, 108)
        ctx.strokeStyle = "#22c55e"
        ctx.lineWidth = 1
        ctx:beginPath()
        ctx:moveTo(520, 34)
        ctx:lineTo(752, 34)
        ctx:stroke()

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#4ade80"
        ctx:fillText("Skilling XP Monitor", 530, 28)
        ctx.font = "11px monospace"
        for i, row in ipairs(latest) do
            ctx.fillStyle = "#e2e8f0"
            local txt = string.format("%-11s %2d/%2d +%d", row.skill, row.level, row.base, row.gain)
            ctx:fillText(txt, 530, 36 + i * 18)
        end
    end,
    onStop = function(reason: string)
        local totalGain = 0
        for _, r in ipairs(latest) do
            totalGain += r.gain
        end
        api.log("XP Monitor stopped:", reason, "total_gain=" .. tostring(totalGain))
    end,
}

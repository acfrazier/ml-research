manifest {
    apiVersion = 2,
    name = "Prayer and Hitpoints Vital Arc Overlay",
    version = "1.0.0",
    author = "vital-hud",
    description = "Draws semicircular HP and Prayer arcs with radial backdrops and low-vital alerts.",
    category = "Telemetry",
    tags = { "vitals", "prayer", "overlay" },
    settings = {
        hpWarnPct = { type = "number", default = 50, min = 10, max = 95, label = "HP warning %" },
        prayWarnPct = { type = "number", default = 30, min = 5, max = 95, label = "Prayer warning %" },
    },
    capabilities = {},
}

local hpPct = 1.0
local prayPct = 1.0
local energy = 0
local inCombat = false
local animating = false
local warnEvents = 0

local function drawSemiArc(ctx: PaintContext, cx: number, cy: number, frac: number, strokeCol: string, label: string)
    local bg = ctx:createRadialGradient(cx, cy, 4, cx, cy, 34)
    bg:addColorStop(0, "rgba(30, 41, 59, 0.9)")
    bg:addColorStop(1, "rgba(15, 23, 42, 0.2)")
    ctx:beginPath()
    ctx:arc(cx, cy, 34, math.pi, 0)
    ctx.fillStyle = bg
    ctx:fill()

    ctx.lineWidth = 5
    ctx.strokeStyle = "#334155"
    ctx:beginPath()
    ctx:arc(cx, cy, 28, math.pi, 0)
    ctx:stroke()

    ctx.strokeStyle = strokeCol
    ctx:beginPath()
    ctx:arc(cx, cy, 28, math.pi, math.pi + math.pi * math.clamp(frac, 0, 1))
    ctx:stroke()

    ctx.font = "11px sans-serif"
    ctx.fillStyle = "#f8fafc"
    ctx.textAlign = "center"
    ctx:fillText(label, cx, cy - 6)
end

return {
    tick = function(api: Api)
        local hp = api.stat("Hitpoints")
        local pr = api.stat("Prayer")
        if hp ~= nil and hp.base > 0 then hpPct = hp.level / hp.base end
        if pr ~= nil and pr.base > 0 then prayPct = pr.level / pr.base end
        energy = api.status.runEnergy()
        inCombat = api.status.inCombat()
        animating = api.status.animating()

        if hpPct * 100 <= api.settings.num("hpWarnPct", 50) or prayPct * 100 <= api.settings.num("prayWarnPct", 30) then
            warnEvents += 1
        end
        if api.status.tick() >= 4 then
            api.stop("Vital arc monitor finished")
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx.fillStyle = "rgba(15, 23, 42, 0.8)"
        ctx:fillRect(10, 10, 196, 78)
        drawSemiArc(ctx, 60, 62, hpPct, "#ef4444", string.format("HP %d%%", math.floor(hpPct * 100)))
        drawSemiArc(ctx, 152, 62, prayPct, "#38bdf8", string.format("PR %d%%", math.floor(prayPct * 100)))
        ctx.textAlign = "left"
        ctx.font = "10px monospace"
        ctx.fillStyle = if inCombat then "#fca5a5" else "#cbd5e1"
        ctx:fillText(string.format("Run:%d%% Anim:%s Cbt:%s", energy, tostring(animating), tostring(inCombat)), 18, 82)
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Vital Arc stopped:", reason, "warnings=" .. tostring(warnEvents))
    end,
}

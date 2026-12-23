manifest {
    apiVersion = 2,
    name = "Tile and Animation Watchdog",
    version = "1.0.0",
    author = "watchdog-ops",
    description = "Counts stationary non-animating ticks and draws a compact corner pill.",
    category = "Telemetry",
    tags = { "watchdog", "idle", "status" },
    settings = {
        idleLimit = { type = "number", default = 4, min = 1, max = 12, label = "Idle tick threshold" },
    },
    capabilities = {},
}

local prevX: number? = nil
local prevZ: number? = nil
local idleTicks = 0
local lastTick = 0
local playerName = "unknown"

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        lastTick = api.status.tick()
        playerName = api.status.name() or "unknown"
        local x, z, _ = api.status.tile()
        local animating = api.status.animating()

        if x ~= nil and z ~= nil and x == prevX and z == prevZ and not animating then
            idleTicks += 1
        else
            idleTicks = 0
        end
        prevX, prevZ = x, z

        if idleTicks >= api.settings.num("idleLimit", 4) then
            api.log("Idle limit reached for", playerName, "at tick", lastTick)
            api.stop("Idle for " .. tostring(idleTicks) .. " ticks")
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx:save()
        ctx:beginPath()
        ctx:moveTo(570, 12)
        ctx:lineTo(740, 12)
        ctx:quadraticCurveTo(754, 12, 754, 26)
        ctx:quadraticCurveTo(754, 40, 740, 40)
        ctx:lineTo(570, 40)
        ctx:quadraticCurveTo(556, 40, 556, 26)
        ctx:quadraticCurveTo(556, 12, 570, 12)
        ctx:closePath()
        ctx.fillStyle = if idleTicks >= 3 then "rgba(185, 28, 28, 0.88)" else "rgba(15, 23, 42, 0.85)"
        ctx:fill()

        ctx.font = "11px sans-serif"
        ctx.fillStyle = "#ffffff"
        ctx.textBaseline = "middle"
        ctx:fillText(string.format("%s | Idle %d | t=%d", playerName, idleTicks, lastTick), 568, 26)
        ctx:restore()
    end,
    onStop = function(reason: string)
        api.log("Watchdog stopped:", reason, "final_idle=" .. tostring(idleTicks))
    end,
}

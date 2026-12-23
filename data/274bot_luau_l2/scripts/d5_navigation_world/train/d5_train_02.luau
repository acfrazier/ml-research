--!nonstrict
manifest {
    apiVersion = 2,
    name = "Nearest Bank Recall",
    version = "1.0.0",
    author = "274bot",
    description = "Queues a walk to the nearest packed bank stand when backpack space runs low.",
    category = "Navigation",
    tags = { "bank", "navigation", "utility" },
    settings = {
        minFreeSlots = {
            type = "number",
            default = 4,
            min = 0,
            max = 28,
            label = "Min free slots",
        },
        forceBank = {
            type = "boolean",
            default = true,
            label = "Bank immediately",
        },
    },
    capabilities = {},
}

local hudNote = "checking bag"

return {
    tick = function(api: Api)
        local freeSlots = api.inventory.free()
        local energy = api.status.runEnergy()
        local minFree = api.settings.num("minFreeSlots", 4)
        local forceNow = api.settings.bool("forceBank", true)

        if forceNow or freeSlots <= minFree then
            hudNote = "heading to nearest bank"
            api.log("queuing nearest bank walk", "free=" .. tostring(freeSlots), "energy=" .. tostring(energy))
            api.walk.nearestBank()
            api.wait()
            api.stop("nearest bank walk queued")
        end

        hudNote = "holding position"
        api.wait()
        api.stop("bag still has space")
    end,

    onPaint = function(ctx: PaintContext)
        local x, z = api.status.tile()
        ctx.fillStyle = "rgba(18, 22, 28, 0.8)"
        ctx:fillRect(10, 10, 210, 56)
        ctx.fillStyle = "#f2f5f8"
        ctx.font = "12px monospace"
        ctx:fillText("Recall: " .. hudNote, 18, 28)
        ctx:fillText("Tile: " .. tostring(x or 0) .. "," .. tostring(z or 0) .. "  Run: " .. tostring(api.status.runEnergy()) .. "%", 18, 48)
    end,
}

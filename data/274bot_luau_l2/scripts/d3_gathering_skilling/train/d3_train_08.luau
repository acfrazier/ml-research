manifest {
    apiVersion = 2,
    name = "Knife Log Fletcher",
    version = "1.0",
    author = "BowyerLab",
    description = "Fletch carried logs with a knife while tracking backpack occupancy.",
    category = "Skilling",
    tags = { "fletching", "knife", "inventory" },
    settings = {
        batches = { type = "number", default = 3, min = 1, max = 25, label = "Fletch batches" },
    },
    capabilities = {},
}

local completed = 0
local lastFree = 0

local function hasItemByName(api: Api, targetName: string): boolean
    for _, row in ipairs(api.inventory.items()) do
        if row.name == targetName and row.count > 0 then
            return true
        end
    end
    return false
end

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        lastFree = api.inventory.free()
        if api.status.animating() then
            api.wait()
            return
        end
        local goal = api.settings.num("batches", 3)
        if completed >= goal then
            api.stop("Fletching goal met (" .. tostring(completed) .. ")")
        end
        if not hasItemByName(api, "Knife") or not hasItemByName(api, "Logs") then
            api.stop("Need both Knife and Logs in backpack")
        end
        local fletch = api.stat("fletching")
        api.inventory.useOn("Knife", "Logs")
        completed += 1
        api.log("Fletched batch", completed, "free slots:", lastFree, "lvl:", if fletch ~= nil then fletch.base else 1)
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        local grad = ctx:createLinearGradient(8, 8, 228, 56)
        grad:addColorStop(0, "rgba(25, 45, 35, 0.85)")
        grad:addColorStop(1, "rgba(12, 20, 18, 0.85)")
        ctx.fillStyle = grad
        ctx:fillRect(8, 8, 220, 48)
        ctx.fillStyle = "#90ee90"
        ctx.font = "12px sans-serif"
        ctx:fillText(string.format("Fletch batches: %d  Free: %d", completed, lastFree), 16, 36)
    end,
}
